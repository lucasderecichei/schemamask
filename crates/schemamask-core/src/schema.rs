//! JSON Schema parser, `$ref` resolver, depth-bounder, and IR compiler.

use rustc_hash::{FxHashMap, FxHashSet};
use serde_json::{Map, Value};

use crate::dfa::try_compile_nfa_to_dfa;
use crate::error::SchemaError;
use crate::nfa::build_nfa;
use crate::regex_nfa::{parse_regex_hir, StringFormat, StringPattern};

/// Configuration options for compiling a JSON Schema into a byte-level DFA.
#[derive(Clone, Debug)]
pub struct CompileOptions {
    /// Maximum nesting depth for containers (`object` / `array`), default `8`.
    ///
    /// Depth `0` is the root JSON value. Entering an object property value or
    /// array element increments the depth by `1`.
    pub max_depth: usize,
    /// Maximum estimated NFA state count for an unordered object expansion before
    /// falling back to canonical (schema-declaration) property order (default `4096`).
    pub unordered_state_budget: usize,
    /// Maximum number of properties in a single object for which full `2^N`
    /// unordered key permutations are expanded (default `5`).
    pub max_unordered_properties: usize,
    /// Maximum number of DFA states permitted during subset construction (default `250_000`).
    pub max_dfa_states: usize,
    /// Allow optional RFC 8259 whitespace before and after the root JSON value (default `true`).
    pub allow_root_whitespace: bool,
    /// Allow arbitrary-length JSON number exponents (`[eE][+-]?[0-9]+`) instead of capping
    /// exponents at `<= 308` for IEEE-754 `f64` parser safety (default `false`).
    pub allow_unbounded_exponents: bool,
}

impl Default for CompileOptions {
    fn default() -> Self {
        Self {
            max_depth: 8,
            unordered_state_budget: 4096,
            max_unordered_properties: 5,
            max_dfa_states: 250_000,
            allow_root_whitespace: true,
            allow_unbounded_exponents: false,
        }
    }
}

/// Property definition inside an object IR node.
#[derive(Clone, Debug)]
pub(crate) struct PropertyIr {
    pub name: String,
    pub required: bool,
    pub schema: SchemaIr,
}

/// Handling of properties not listed in `properties`.
#[derive(Clone, Debug)]
pub(crate) enum AdditionalPropsIr {
    /// Additional properties are forbidden; `explicit == true` iff `"additionalProperties": false`.
    Forbid { explicit: bool },
    /// Additional properties are allowed if they match `schema`; `explicit == true` iff `"additionalProperties"` was set.
    Allow {
        schema: Box<SchemaIr>,
        explicit: bool,
    },
}

impl AdditionalPropsIr {
    #[inline]
    pub fn is_forbid(&self) -> bool {
        matches!(self, Self::Forbid { .. })
    }

    #[inline]
    pub fn allowed_schema(&self) -> Option<&SchemaIr> {
        match self {
            Self::Forbid { .. } => None,
            Self::Allow { schema, .. } => Some(schema),
        }
    }
}

/// Depth-bounded, `$ref`-resolved Intermediate Representation of a JSON Schema.
#[derive(Clone, Debug)]
pub(crate) enum SchemaIr {
    Never,
    Null,
    Boolean,
    Integer,
    Number,
    String {
        min_length: Option<usize>,
        max_length: Option<usize>,
        patterns: Vec<StringPattern>,
    },
    Const(Value),
    Array {
        items: Box<SchemaIr>,
        prefix_items: Vec<SchemaIr>,
        min_items: usize,
        max_items: Option<usize>,
    },
    Object {
        properties: Vec<PropertyIr>,
        additional: AdditionalPropsIr,
        min_properties: Option<usize>,
        max_properties: Option<usize>,
        unordered: bool,
    },
    AnyOf(Vec<SchemaIr>),
}

impl SchemaIr {
    pub fn is_never(&self) -> bool {
        matches!(self, SchemaIr::Never)
    }

    /// Rough estimate of NFA states for choosing unordered vs canonical object order.
    fn estimated_states(&self) -> usize {
        match self {
            SchemaIr::Never => 0,
            SchemaIr::Null | SchemaIr::Boolean => 6,
            SchemaIr::Integer => 8,
            SchemaIr::Number => 16,
            SchemaIr::String { patterns, .. } => 24 + patterns.len() * 32,
            SchemaIr::Const(v) => estimate_const_states(v),
            SchemaIr::Array {
                items,
                prefix_items,
                max_items,
                ..
            } => {
                let prefix_cost: usize = prefix_items.iter().map(Self::estimated_states).sum();
                let item_cost = items.estimated_states();
                let reps = max_items.unwrap_or(1).min(8);
                8 + prefix_cost + item_cost.saturating_mul(reps.max(1))
            }
            SchemaIr::Object {
                properties,
                additional,
                ..
            } => {
                let props_cost: usize = properties
                    .iter()
                    .map(|p| p.name.len() + 6 + p.schema.estimated_states())
                    .sum();
                let add_cost = match additional.allowed_schema() {
                    None => 0,
                    Some(s) => 24 + s.estimated_states(),
                };
                8 + props_cost + add_cost
            }
            SchemaIr::AnyOf(items) => items
                .iter()
                .map(Self::estimated_states)
                .sum::<usize>()
                .max(1),
        }
    }
}

fn estimate_const_states(v: &Value) -> usize {
    match v {
        Value::Null | Value::Bool(_) | Value::Number(_) => 8,
        Value::String(s) => s.len() + 2,
        Value::Array(arr) => 4 + arr.iter().map(estimate_const_states).sum::<usize>(),
        Value::Object(map) => {
            4 + map
                .iter()
                .map(|(k, val)| k.len() + 4 + estimate_const_states(val))
                .sum::<usize>()
        }
    }
}

/// Parses a JSON Schema value into a depth-bounded, simplified `SchemaIr`.
pub(crate) fn parse_schema(
    root: &Value,
    options: &CompileOptions,
) -> Result<SchemaIr, SchemaError> {
    let mut active_refs = Vec::new();
    let ir = compile_node(root, root, 0, options, &mut active_refs)?;
    if ir.is_never() {
        return Err(SchemaError::Unsatisfiable(
            "root schema admits no valid JSON values within max_depth".to_string(),
        ));
    }
    Ok(ir)
}

fn compile_node(
    node: &Value,
    root: &Value,
    depth: usize,
    options: &CompileOptions,
    active_refs: &mut Vec<String>,
) -> Result<SchemaIr, SchemaError> {
    match node {
        Value::Bool(true) => Ok(expand_any(depth, options)),
        Value::Bool(false) => Ok(SchemaIr::Never),
        Value::Object(obj) => compile_object_node(obj, root, depth, options, active_refs),
        _ => Err(SchemaError::InvalidSchema(
            "JSON Schema must be an object or boolean".to_string(),
        )),
    }
}

fn has_local_constraint_keywords(obj: &Map<String, Value>) -> bool {
    const CONSTRAINT_KEYS: &[&str] = &[
        "type",
        "properties",
        "required",
        "additionalProperties",
        "minProperties",
        "maxProperties",
        "items",
        "prefixItems",
        "additionalItems",
        "minItems",
        "maxItems",
        "minLength",
        "maxLength",
        "pattern",
        "format",
    ];
    CONSTRAINT_KEYS.iter().any(|k| obj.contains_key(*k))
}

fn compile_object_node(
    obj: &Map<String, Value>,
    root: &Value,
    depth: usize,
    options: &CompileOptions,
    active_refs: &mut Vec<String>,
) -> Result<SchemaIr, SchemaError> {
    let mut clauses: Vec<SchemaIr> = Vec::new();

    // 1. Handle $ref with active-stack non-container cycle guard (Draft 2020-12 allows sibling keywords).
    if let Some(ref_val) = obj.get("$ref") {
        let ref_str = ref_val
            .as_str()
            .ok_or_else(|| SchemaError::InvalidSchema("$ref must be a string".to_string()))?;
        if active_refs.iter().any(|r| r == ref_str) {
            return Err(SchemaError::InvalidSchema(format!(
                "cyclic non-container $ref `{ref_str}`"
            )));
        }
        let target = resolve_json_pointer(root, ref_str)?;
        if depth > options.max_depth {
            return Ok(SchemaIr::Never);
        }
        active_refs.push(ref_str.to_string());
        let res = compile_node(target, root, depth, options, active_refs);
        active_refs.pop();
        clauses.push(res?);
    }

    // 2. Handle allOf (conjoin every branch).
    if let Some(all_of_val) = obj.get("allOf") {
        let arr = all_of_val
            .as_array()
            .ok_or_else(|| SchemaError::InvalidSchema("allOf must be an array".to_string()))?;
        if arr.is_empty() {
            return Err(SchemaError::InvalidSchema(
                "allOf must be a non-empty array".to_string(),
            ));
        }
        for sub in arr {
            clauses.push(compile_node(sub, root, depth, options, active_refs)?);
        }
    }

    // 3. Handle anyOf / oneOf.
    if let Some(any_of_val) = obj.get("anyOf") {
        let arr = any_of_val
            .as_array()
            .ok_or_else(|| SchemaError::InvalidSchema("anyOf must be an array".to_string()))?;
        let mut branches = Vec::with_capacity(arr.len());
        for sub in arr {
            branches.push(compile_node(sub, root, depth, options, active_refs)?);
        }
        clauses.push(simplify_any_of(branches));
    }

    if let Some(one_of_val) = obj.get("oneOf") {
        let arr = one_of_val
            .as_array()
            .ok_or_else(|| SchemaError::InvalidSchema("oneOf must be an array".to_string()))?;
        let mut branches = Vec::with_capacity(arr.len());
        for sub in arr {
            branches.push(compile_node(sub, root, depth, options, active_refs)?);
        }
        clauses.push(simplify_any_of(branches));
    }

    // 4. Handle const.
    if let Some(const_val) = obj.get("const") {
        clauses.push(SchemaIr::Const(const_val.clone()));
    }

    // 5. Handle enum.
    if let Some(enum_val) = obj.get("enum") {
        let arr = enum_val
            .as_array()
            .ok_or_else(|| SchemaError::InvalidSchema("enum must be an array".to_string()))?;
        let branches: Vec<SchemaIr> = arr.iter().cloned().map(SchemaIr::Const).collect();
        clauses.push(simplify_any_of(branches));
    }

    // 6. Handle local type / structural keywords (if any are present).
    if has_local_constraint_keywords(obj) {
        let local_ir = compile_local_constraints(obj, root, depth, options)?;
        clauses.push(local_ir);
    }

    if clauses.is_empty() {
        // Empty schema `{}` (or metadata-only schema like `{"title": "...", "description": "..."}`) -> Any.
        return Ok(expand_any(depth, options));
    }

    let mut iter = clauses.into_iter();
    let mut acc = iter.next().unwrap();
    for next in iter {
        if acc.is_never() {
            return Ok(SchemaIr::Never);
        }
        acc = intersect_ir(acc, next, options)?;
    }
    Ok(acc)
}

fn compile_local_constraints(
    obj: &Map<String, Value>,
    root: &Value,
    depth: usize,
    options: &CompileOptions,
) -> Result<SchemaIr, SchemaError> {
    if let Some(type_val) = obj.get("type") {
        let types = parse_type_list(type_val)?;
        if types.is_empty() {
            return Ok(SchemaIr::Never);
        }
        if types.len() == 1 {
            return compile_typed_node(&types[0], obj, root, depth, options);
        }
        let mut branches = Vec::with_capacity(types.len());
        for t in types {
            branches.push(compile_typed_node(&t, obj, root, depth, options)?);
        }
        return Ok(simplify_any_of(branches));
    }

    // Infer type when `type` is omitted but structural keywords are present.
    if obj.contains_key("properties")
        || obj.contains_key("required")
        || obj.contains_key("additionalProperties")
        || obj.contains_key("minProperties")
        || obj.contains_key("maxProperties")
    {
        return compile_typed_node("object", obj, root, depth, options);
    }
    if obj.contains_key("items")
        || obj.contains_key("prefixItems")
        || obj.contains_key("additionalItems")
        || obj.contains_key("minItems")
        || obj.contains_key("maxItems")
    {
        return compile_typed_node("array", obj, root, depth, options);
    }
    if obj.contains_key("minLength")
        || obj.contains_key("maxLength")
        || obj.contains_key("pattern")
        || obj.contains_key("format")
    {
        return compile_typed_node("string", obj, root, depth, options);
    }

    Ok(expand_any(depth, options))
}

fn compile_typed_node(
    ty: &str,
    obj: &Map<String, Value>,
    root: &Value,
    depth: usize,
    options: &CompileOptions,
) -> Result<SchemaIr, SchemaError> {
    match ty {
        "null" => Ok(SchemaIr::Null),
        "boolean" => Ok(SchemaIr::Boolean),
        "integer" => Ok(SchemaIr::Integer),
        "number" => Ok(SchemaIr::Number),
        "string" => compile_string_node(obj),
        "array" => compile_array_node(obj, root, depth, options),
        "object" => compile_object_typed(obj, root, depth, options),
        other => Err(SchemaError::InvalidSchema(format!(
            "unsupported JSON Schema type `{other}`"
        ))),
    }
}

fn compile_string_node(obj: &Map<String, Value>) -> Result<SchemaIr, SchemaError> {
    let min_length = parse_optional_usize(obj.get("minLength"), "minLength")?;
    let max_length = parse_optional_usize(obj.get("maxLength"), "maxLength")?;
    if let (Some(min), Some(max)) = (min_length, max_length) {
        if min > max {
            return Ok(SchemaIr::Never);
        }
    }

    let mut patterns = Vec::new();
    if let Some(pat_val) = obj.get("pattern") {
        let pat_str = pat_val
            .as_str()
            .ok_or_else(|| SchemaError::InvalidSchema("pattern must be a string".to_string()))?;
        // Validate regex syntax eagerly even if inside an optional branch.
        let _ = parse_regex_hir(pat_str)?;
        patterns.push(StringPattern::Regex(pat_str.to_string()));
    }
    if let Some(fmt_val) = obj.get("format") {
        let fmt_str = fmt_val
            .as_str()
            .ok_or_else(|| SchemaError::InvalidSchema("format must be a string".to_string()))?;
        if let Some(fmt) = StringFormat::parse(fmt_str) {
            patterns.push(StringPattern::Format(fmt));
        }
    }

    Ok(SchemaIr::String {
        min_length,
        max_length,
        patterns,
    })
}

fn compile_array_node(
    obj: &Map<String, Value>,
    root: &Value,
    depth: usize,
    options: &CompileOptions,
) -> Result<SchemaIr, SchemaError> {
    let min_items = parse_optional_usize(obj.get("minItems"), "minItems")?.unwrap_or(0);
    let max_items = parse_optional_usize(obj.get("maxItems"), "maxItems")?;
    if let Some(max) = max_items {
        if min_items > max {
            return Ok(SchemaIr::Never);
        }
    }

    // Depth bound: arrays at depth > max_depth cannot exist; at depth == max_depth only `[]` is allowed.
    if depth > options.max_depth {
        return Ok(SchemaIr::Never);
    }
    if depth == options.max_depth {
        if min_items > 0 {
            return Ok(SchemaIr::Never);
        }
        return Ok(SchemaIr::Array {
            items: Box::new(SchemaIr::Never),
            prefix_items: Vec::new(),
            min_items: 0,
            max_items: Some(0),
        });
    }

    // Entering container elements increments depth, so each child gets a fresh non-container $ref stack.
    let mut child_refs = Vec::new();
    let mut prefix_items = Vec::new();
    let items_ir = match obj.get("prefixItems") {
        Some(Value::Array(arr)) => {
            for sub in arr {
                let ir = compile_node(sub, root, depth + 1, options, &mut child_refs)?;
                prefix_items.push(ir);
            }
            match obj.get("items") {
                Some(v) => compile_node(v, root, depth + 1, options, &mut child_refs)?,
                None => expand_any(depth + 1, options),
            }
        }
        Some(_) => {
            return Err(SchemaError::InvalidSchema(
                "prefixItems must be an array".to_string(),
            ));
        }
        None => match obj.get("items") {
            Some(Value::Array(arr)) => {
                for sub in arr {
                    prefix_items.push(compile_node(
                        sub,
                        root,
                        depth + 1,
                        options,
                        &mut child_refs,
                    )?);
                }
                match obj.get("additionalItems") {
                    Some(v) => compile_node(v, root, depth + 1, options, &mut child_refs)?,
                    None => expand_any(depth + 1, options),
                }
            }
            Some(sub) => compile_node(sub, root, depth + 1, options, &mut child_refs)?,
            None => expand_any(depth + 1, options),
        },
    };

    finalize_array_ir(prefix_items, items_ir, min_items, max_items)
}

fn finalize_array_ir(
    mut prefix_items: Vec<SchemaIr>,
    items_ir: SchemaIr,
    min_items: usize,
    max_items: Option<usize>,
) -> Result<SchemaIr, SchemaError> {
    if let Some(max) = max_items {
        if min_items > max {
            return Ok(SchemaIr::Never);
        }
    }

    // If any required prefix item is unsatisfiable, the array is unsatisfiable.
    for (idx, p) in prefix_items.iter().enumerate() {
        if idx < min_items && p.is_never() {
            return Ok(SchemaIr::Never);
        }
    }
    // Truncate prefix_items at first Never (since no items can follow it) and cap max_items accordingly.
    if let Some(first_never) = prefix_items.iter().position(SchemaIr::is_never) {
        prefix_items.truncate(first_never);
        let capped_max = max_items.map_or(first_never, |m| m.min(first_never));
        if min_items > capped_max {
            return Ok(SchemaIr::Never);
        }
        return Ok(SchemaIr::Array {
            items: Box::new(SchemaIr::Never),
            prefix_items,
            min_items,
            max_items: Some(capped_max),
        });
    }

    // If trailing `items` is Never, array can hold at most `prefix_items.len()` elements.
    if items_ir.is_never() {
        let cap = prefix_items.len();
        let effective_max = max_items.map_or(cap, |m| m.min(cap));
        if min_items > effective_max {
            return Ok(SchemaIr::Never);
        }
        return Ok(SchemaIr::Array {
            items: Box::new(SchemaIr::Never),
            prefix_items,
            min_items,
            max_items: Some(effective_max),
        });
    }

    Ok(SchemaIr::Array {
        items: Box::new(items_ir),
        prefix_items,
        min_items,
        max_items,
    })
}

fn compile_object_typed(
    obj: &Map<String, Value>,
    root: &Value,
    depth: usize,
    options: &CompileOptions,
) -> Result<SchemaIr, SchemaError> {
    if depth > options.max_depth {
        return Ok(SchemaIr::Never);
    }

    let min_properties = parse_optional_usize(obj.get("minProperties"), "minProperties")?;
    let max_properties = parse_optional_usize(obj.get("maxProperties"), "maxProperties")?;
    if let (Some(min), Some(max)) = (min_properties, max_properties) {
        if min > max {
            return Ok(SchemaIr::Never);
        }
    }

    let required_list: Vec<String> = match obj.get("required") {
        Some(Value::Array(arr)) => arr
            .iter()
            .map(|v| {
                v.as_str().map(ToOwned::to_owned).ok_or_else(|| {
                    SchemaError::InvalidSchema("required entries must be strings".into())
                })
            })
            .collect::<Result<Vec<_>, _>>()?,
        Some(_) => {
            return Err(SchemaError::InvalidSchema(
                "required must be an array of strings".to_string(),
            ));
        }
        None => Vec::new(),
    };
    let required_set: FxHashSet<String> = required_list.iter().cloned().collect();

    if let Some(max_p) = max_properties {
        if required_set.len() > max_p {
            return Ok(SchemaIr::Never);
        }
    }

    let props_map = match obj.get("properties") {
        Some(Value::Object(m)) => Some(m),
        Some(_) => {
            return Err(SchemaError::InvalidSchema(
                "properties must be an object".to_string(),
            ));
        }
        None => None,
    };
    let has_properties = props_map.is_some();

    // At depth == max_depth, only empty `{}` is allowed (if no required properties and minProperties == 0).
    if depth == options.max_depth {
        if !required_set.is_empty() || min_properties.unwrap_or(0) > 0 {
            return Ok(SchemaIr::Never);
        }
        return Ok(SchemaIr::Object {
            properties: Vec::new(),
            additional: AdditionalPropsIr::Forbid { explicit: true },
            min_properties: Some(0),
            max_properties: Some(0),
            unordered: false,
        });
    }

    let mut child_refs = Vec::new();

    // Default `additionalProperties`: Forbid (non-explicit) when `properties` is specified,
    // Allow(Any, non-explicit) otherwise.
    let additional_ir = match obj.get("additionalProperties") {
        Some(Value::Bool(false)) => AdditionalPropsIr::Forbid { explicit: true },
        Some(Value::Bool(true)) => AdditionalPropsIr::Allow {
            schema: Box::new(expand_any(depth + 1, options)),
            explicit: true,
        },
        Some(sub) => {
            let compiled = compile_node(sub, root, depth + 1, options, &mut child_refs)?;
            if compiled.is_never() {
                AdditionalPropsIr::Forbid { explicit: true }
            } else {
                AdditionalPropsIr::Allow {
                    schema: Box::new(compiled),
                    explicit: true,
                }
            }
        }
        None => {
            if has_properties {
                AdditionalPropsIr::Forbid { explicit: false }
            } else {
                AdditionalPropsIr::Allow {
                    schema: Box::new(expand_any(depth + 1, options)),
                    explicit: false,
                }
            }
        }
    };

    let mut properties = Vec::new();
    let mut seen_keys = FxHashSet::default();

    if let Some(map) = props_map {
        for (name, sub) in map {
            seen_keys.insert(name.clone());
            let is_req = required_set.contains(name);
            let sub_ir = compile_node(sub, root, depth + 1, options, &mut child_refs)?;
            if sub_ir.is_never() {
                if is_req {
                    return Ok(SchemaIr::Never);
                }
                // Optional unsatisfiable property is omitted.
                continue;
            }
            properties.push(PropertyIr {
                name: name.clone(),
                required: is_req,
                schema: sub_ir,
            });
        }
    }

    // Any required key not in `properties` must satisfy `additionalProperties`.
    for req_name in &required_list {
        if !seen_keys.contains(req_name) {
            seen_keys.insert(req_name.clone());
            match &additional_ir {
                AdditionalPropsIr::Forbid { .. } => return Ok(SchemaIr::Never),
                AdditionalPropsIr::Allow { schema, .. } => {
                    properties.push(PropertyIr {
                        name: req_name.clone(),
                        required: true,
                        schema: (**schema).clone(),
                    });
                }
            }
        }
    }

    finalize_object_ir(
        properties,
        additional_ir,
        min_properties,
        max_properties,
        options,
    )
}

fn finalize_object_ir(
    properties: Vec<PropertyIr>,
    additional: AdditionalPropsIr,
    min_properties: Option<usize>,
    max_properties: Option<usize>,
    options: &CompileOptions,
) -> Result<SchemaIr, SchemaError> {
    let min_p = min_properties.unwrap_or(0);
    if let Some(max_p) = max_properties {
        if min_p > max_p {
            return Ok(SchemaIr::Never);
        }
        let num_req = properties.iter().filter(|p| p.required).count();
        if num_req > max_p {
            return Ok(SchemaIr::Never);
        }
    }
    if additional.is_forbid() && min_p > properties.len() {
        return Ok(SchemaIr::Never);
    }

    let unordered = should_use_unordered(
        &properties,
        &additional,
        min_properties,
        max_properties,
        options,
    );

    Ok(SchemaIr::Object {
        properties,
        additional,
        min_properties,
        max_properties,
        unordered,
    })
}

fn should_use_unordered(
    properties: &[PropertyIr],
    additional: &AdditionalPropsIr,
    min_properties: Option<usize>,
    max_properties: Option<usize>,
    options: &CompileOptions,
) -> bool {
    let k = properties.len();
    if k <= 1 {
        return true;
    }
    if k > options.max_unordered_properties || options.unordered_state_budget == 0 {
        return false;
    }
    let count_factor = if !additional.is_forbid()
        && (min_properties.unwrap_or(0) > 0 || max_properties.is_some())
    {
        let cap = max_properties.unwrap_or_else(|| min_properties.unwrap_or(0).max(1));
        if cap > 16 {
            return false;
        }
        cap + 1
    } else {
        1
    };

    let multiplier = 1usize.checked_shl((k - 1) as u32).unwrap_or(usize::MAX);
    let children_cost: usize = properties
        .iter()
        .map(|p| p.name.len() + 6 + p.schema.estimated_states())
        .sum();
    let add_cost = match additional.allowed_schema() {
        None => 0,
        Some(s) => 24 + s.estimated_states(),
    };
    let est = multiplier
        .saturating_mul(count_factor)
        .saturating_mul(children_cost.saturating_add(add_cost));
    est <= options.unordered_state_budget
}

/// Intersects two `SchemaIr` nodes (used by `allOf` and Draft 2020-12 `$ref` sibling keywords).
fn intersect_ir(
    a: SchemaIr,
    b: SchemaIr,
    options: &CompileOptions,
) -> Result<SchemaIr, SchemaError> {
    match (a, b) {
        (SchemaIr::Never, _) | (_, SchemaIr::Never) => Ok(SchemaIr::Never),
        (SchemaIr::AnyOf(branches), other) => {
            let mut out = Vec::with_capacity(branches.len());
            for br in branches {
                out.push(intersect_ir(br, other.clone(), options)?);
            }
            Ok(simplify_any_of(out))
        }
        (other, SchemaIr::AnyOf(branches)) => {
            let mut out = Vec::with_capacity(branches.len());
            for br in branches {
                out.push(intersect_ir(other.clone(), br, options)?);
            }
            Ok(simplify_any_of(out))
        }
        (SchemaIr::Const(v), other) => {
            if value_matches_ir(&v, &other, options)? {
                Ok(SchemaIr::Const(v))
            } else {
                Ok(SchemaIr::Never)
            }
        }
        (other, SchemaIr::Const(v)) => {
            if value_matches_ir(&v, &other, options)? {
                Ok(SchemaIr::Const(v))
            } else {
                Ok(SchemaIr::Never)
            }
        }
        (SchemaIr::Null, SchemaIr::Null) => Ok(SchemaIr::Null),
        (SchemaIr::Boolean, SchemaIr::Boolean) => Ok(SchemaIr::Boolean),
        (SchemaIr::Integer, SchemaIr::Integer)
        | (SchemaIr::Integer, SchemaIr::Number)
        | (SchemaIr::Number, SchemaIr::Integer) => Ok(SchemaIr::Integer),
        (SchemaIr::Number, SchemaIr::Number) => Ok(SchemaIr::Number),
        (
            SchemaIr::String {
                min_length: min1,
                max_length: max1,
                patterns: p1,
            },
            SchemaIr::String {
                min_length: min2,
                max_length: max2,
                patterns: p2,
            },
        ) => {
            let min_length = match (min1, min2) {
                (Some(x), Some(y)) => Some(x.max(y)),
                (x, y) => x.or(y),
            };
            let max_length = match (max1, max2) {
                (Some(x), Some(y)) => Some(x.min(y)),
                (x, y) => x.or(y),
            };
            if let (Some(mn), Some(mx)) = (min_length, max_length) {
                if mn > mx {
                    return Ok(SchemaIr::Never);
                }
            }
            let mut patterns = p1;
            for pat in p2 {
                if !patterns.contains(&pat) {
                    patterns.push(pat);
                }
            }
            Ok(SchemaIr::String {
                min_length,
                max_length,
                patterns,
            })
        }
        (
            SchemaIr::Array {
                items: i1,
                prefix_items: p1,
                min_items: min1,
                max_items: max1,
            },
            SchemaIr::Array {
                items: i2,
                prefix_items: p2,
                min_items: min2,
                max_items: max2,
            },
        ) => {
            let min_items = min1.max(min2);
            let max_items = match (max1, max2) {
                (Some(x), Some(y)) => Some(x.min(y)),
                (x, y) => x.or(y),
            };
            let prefix_len = p1.len().max(p2.len());
            let mut prefix_items = Vec::with_capacity(prefix_len);
            for idx in 0..prefix_len {
                let s1 = p1.get(idx).unwrap_or(&i1).clone();
                let s2 = p2.get(idx).unwrap_or(&i2).clone();
                prefix_items.push(intersect_ir(s1, s2, options)?);
            }
            let items = intersect_ir(*i1, *i2, options)?;
            finalize_array_ir(prefix_items, items, min_items, max_items)
        }
        (
            SchemaIr::Object {
                properties: props1,
                additional: add1,
                min_properties: min1,
                max_properties: max1,
                ..
            },
            SchemaIr::Object {
                properties: props2,
                additional: add2,
                min_properties: min2,
                max_properties: max2,
                ..
            },
        ) => intersect_objects(props1, add1, min1, max1, props2, add2, min2, max2, options),
        _ => Ok(SchemaIr::Never),
    }
}

#[allow(clippy::too_many_arguments)]
fn intersect_objects(
    props1: Vec<PropertyIr>,
    add1: AdditionalPropsIr,
    min1: Option<usize>,
    max1: Option<usize>,
    props2: Vec<PropertyIr>,
    add2: AdditionalPropsIr,
    min2: Option<usize>,
    max2: Option<usize>,
    options: &CompileOptions,
) -> Result<SchemaIr, SchemaError> {
    let min_properties = match (min1, min2) {
        (Some(x), Some(y)) => Some(x.max(y)),
        (x, y) => x.or(y),
    };
    let max_properties = match (max1, max2) {
        (Some(x), Some(y)) => Some(x.min(y)),
        (x, y) => x.or(y),
    };

    let map2: FxHashMap<String, PropertyIr> =
        props2.iter().map(|p| (p.name.clone(), p.clone())).collect();
    let map1_names: FxHashSet<String> = props1.iter().map(|p| p.name.clone()).collect();

    let mut merged = Vec::with_capacity(props1.len() + props2.len());

    // Process keys declared in `props1` (and possibly also in `props2`).
    for p1 in props1 {
        if let Some(p2) = map2.get(&p1.name) {
            let req = p1.required || p2.required;
            let schema = intersect_ir(p1.schema, p2.schema.clone(), options)?;
            if schema.is_never() {
                if req {
                    return Ok(SchemaIr::Never);
                }
                continue;
            }
            merged.push(PropertyIr {
                name: p1.name,
                required: req,
                schema,
            });
        } else {
            // Declared only in `props1`: check against `add2`.
            match &add2 {
                AdditionalPropsIr::Forbid { explicit: true } => {
                    if p1.required {
                        return Ok(SchemaIr::Never);
                    }
                    // Forbidden by `obj2`, so omitted if optional.
                }
                AdditionalPropsIr::Forbid { explicit: false } => {
                    // `obj2` only defaulted `Forbid` for its own `properties` (composition via allOf).
                    merged.push(p1);
                }
                AdditionalPropsIr::Allow { schema: s2, .. } => {
                    let schema = intersect_ir(p1.schema, (**s2).clone(), options)?;
                    if schema.is_never() {
                        if p1.required {
                            return Ok(SchemaIr::Never);
                        }
                        continue;
                    }
                    merged.push(PropertyIr {
                        name: p1.name,
                        required: p1.required,
                        schema,
                    });
                }
            }
        }
    }

    // Process keys declared ONLY in `props2`.
    for p2 in props2 {
        if map1_names.contains(&p2.name) {
            continue;
        }
        match &add1 {
            AdditionalPropsIr::Forbid { explicit: true } => {
                if p2.required {
                    return Ok(SchemaIr::Never);
                }
            }
            AdditionalPropsIr::Forbid { explicit: false } => {
                merged.push(p2);
            }
            AdditionalPropsIr::Allow { schema: s1, .. } => {
                let schema = intersect_ir((**s1).clone(), p2.schema, options)?;
                if schema.is_never() {
                    if p2.required {
                        return Ok(SchemaIr::Never);
                    }
                    continue;
                }
                merged.push(PropertyIr {
                    name: p2.name,
                    required: p2.required,
                    schema,
                });
            }
        }
    }

    let combined_additional = intersect_additional_props(add1, add2, options)?;
    finalize_object_ir(
        merged,
        combined_additional,
        min_properties,
        max_properties,
        options,
    )
}

fn intersect_additional_props(
    a: AdditionalPropsIr,
    b: AdditionalPropsIr,
    options: &CompileOptions,
) -> Result<AdditionalPropsIr, SchemaError> {
    use AdditionalPropsIr::{Allow, Forbid};
    match (a, b) {
        (Forbid { explicit: true }, _) | (_, Forbid { explicit: true }) => {
            Ok(Forbid { explicit: true })
        }
        (Forbid { explicit: false }, Forbid { explicit: false }) => Ok(Forbid { explicit: false }),
        (
            Forbid { explicit: false },
            Allow {
                explicit: false, ..
            },
        )
        | (
            Allow {
                explicit: false, ..
            },
            Forbid { explicit: false },
        ) => Ok(Forbid { explicit: false }),
        (
            Forbid { explicit: false },
            Allow {
                schema,
                explicit: true,
            },
        )
        | (
            Allow {
                schema,
                explicit: true,
            },
            Forbid { explicit: false },
        ) => Ok(Allow {
            schema,
            explicit: true,
        }),
        (
            Allow {
                schema: s1,
                explicit: e1,
            },
            Allow {
                schema: s2,
                explicit: e2,
            },
        ) => {
            let explicit = e1 || e2;
            let inter = intersect_ir(*s1, *s2, options)?;
            if inter.is_never() {
                Ok(Forbid { explicit })
            } else {
                Ok(Allow {
                    schema: Box::new(inter),
                    explicit,
                })
            }
        }
    }
}

fn value_matches_ir(
    val: &Value,
    ir: &SchemaIr,
    options: &CompileOptions,
) -> Result<bool, SchemaError> {
    match ir {
        SchemaIr::Never => Ok(false),
        SchemaIr::Null => Ok(val.is_null()),
        SchemaIr::Boolean => Ok(val.is_boolean()),
        SchemaIr::Integer => Ok(val.is_i64()
            || val.is_u64()
            || val
                .as_f64()
                .is_some_and(|f| f.is_finite() && f.fract() == 0.0)),
        SchemaIr::Number => Ok(val.is_number()),
        SchemaIr::Const(c) => Ok(val == c),
        SchemaIr::AnyOf(branches) => {
            for b in branches {
                if value_matches_ir(val, b, options)? {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        SchemaIr::String {
            min_length,
            max_length,
            patterns,
        } => {
            let Some(s) = val.as_str() else {
                return Ok(false);
            };
            let char_len = s.chars().count();
            if min_length.is_some_and(|mn| char_len < mn)
                || max_length.is_some_and(|mx| char_len > mx)
            {
                return Ok(false);
            }
            if !patterns.is_empty() {
                let encoded = serde_json::to_string(s)?;
                let mut check_opts = options.clone();
                check_opts.allow_root_whitespace = false;
                for pat in patterns {
                    let sub_ir = SchemaIr::String {
                        min_length: None,
                        max_length: None,
                        patterns: vec![pat.clone()],
                    };
                    let nfa = build_nfa(&sub_ir, &check_opts)?;
                    let Some(dfa) = try_compile_nfa_to_dfa(&nfa, &check_opts)? else {
                        return Ok(false);
                    };
                    if !dfa.accepts_bytes(encoded.as_bytes()) {
                        return Ok(false);
                    }
                }
            }
            Ok(true)
        }
        SchemaIr::Array {
            items,
            prefix_items,
            min_items,
            max_items,
        } => {
            let Some(arr) = val.as_array() else {
                return Ok(false);
            };
            if arr.len() < *min_items || max_items.is_some_and(|mx| arr.len() > mx) {
                return Ok(false);
            }
            for (idx, elem) in arr.iter().enumerate() {
                let elem_ir = prefix_items.get(idx).unwrap_or(items);
                if !value_matches_ir(elem, elem_ir, options)? {
                    return Ok(false);
                }
            }
            Ok(true)
        }
        SchemaIr::Object {
            properties,
            additional,
            min_properties,
            max_properties,
            ..
        } => {
            let Some(map) = val.as_object() else {
                return Ok(false);
            };
            if min_properties.is_some_and(|mn| map.len() < mn)
                || max_properties.is_some_and(|mx| map.len() > mx)
            {
                return Ok(false);
            }
            for prop in properties {
                if prop.required && !map.contains_key(&prop.name) {
                    return Ok(false);
                }
            }
            let prop_map: FxHashMap<&str, &SchemaIr> = properties
                .iter()
                .map(|p| (p.name.as_str(), &p.schema))
                .collect();
            for (k, v) in map {
                if let Some(&prop_ir) = prop_map.get(k.as_str()) {
                    if !value_matches_ir(v, prop_ir, options)? {
                        return Ok(false);
                    }
                } else {
                    match additional.allowed_schema() {
                        None => return Ok(false),
                        Some(add_ir) => {
                            if !value_matches_ir(v, add_ir, options)? {
                                return Ok(false);
                            }
                        }
                    }
                }
            }
            Ok(true)
        }
    }
}

fn expand_any(depth: usize, options: &CompileOptions) -> SchemaIr {
    let mut branches = vec![
        SchemaIr::Null,
        SchemaIr::Boolean,
        SchemaIr::Number,
        SchemaIr::String {
            min_length: None,
            max_length: None,
            patterns: Vec::new(),
        },
    ];
    if depth < options.max_depth {
        let child = expand_any(depth + 1, options);
        branches.push(SchemaIr::Array {
            items: Box::new(child.clone()),
            prefix_items: Vec::new(),
            min_items: 0,
            max_items: None,
        });
        branches.push(SchemaIr::Object {
            properties: Vec::new(),
            additional: AdditionalPropsIr::Allow {
                schema: Box::new(child),
                explicit: false,
            },
            min_properties: None,
            max_properties: None,
            unordered: true,
        });
    } else if depth == options.max_depth {
        branches.push(SchemaIr::Array {
            items: Box::new(SchemaIr::Never),
            prefix_items: Vec::new(),
            min_items: 0,
            max_items: Some(0),
        });
        branches.push(SchemaIr::Object {
            properties: Vec::new(),
            additional: AdditionalPropsIr::Forbid { explicit: true },
            min_properties: Some(0),
            max_properties: Some(0),
            unordered: false,
        });
    }
    SchemaIr::AnyOf(branches)
}

fn simplify_any_of(branches: Vec<SchemaIr>) -> SchemaIr {
    let mut flat = Vec::with_capacity(branches.len());
    for b in branches {
        match b {
            SchemaIr::Never => {}
            SchemaIr::AnyOf(inner) => flat.extend(inner),
            other => flat.push(other),
        }
    }
    match flat.len() {
        0 => SchemaIr::Never,
        1 => flat.into_iter().next().unwrap(),
        _ => SchemaIr::AnyOf(flat),
    }
}

fn parse_type_list(val: &Value) -> Result<Vec<String>, SchemaError> {
    match val {
        Value::String(s) => Ok(vec![s.clone()]),
        Value::Array(arr) => {
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                let s = item.as_str().ok_or_else(|| {
                    SchemaError::InvalidSchema("type array entries must be strings".to_string())
                })?;
                out.push(s.to_string());
            }
            Ok(out)
        }
        _ => Err(SchemaError::InvalidSchema(
            "type must be a string or array of strings".to_string(),
        )),
    }
}

fn parse_optional_usize(val: Option<&Value>, name: &str) -> Result<Option<usize>, SchemaError> {
    match val {
        None => Ok(None),
        Some(v) => {
            let n = v.as_u64().ok_or_else(|| {
                SchemaError::InvalidSchema(format!("{name} must be a non-negative integer"))
            })?;
            Ok(Some(n as usize))
        }
    }
}

fn resolve_json_pointer<'a>(root: &'a Value, pointer: &str) -> Result<&'a Value, SchemaError> {
    if pointer == "#" {
        return Ok(root);
    }
    let rest = pointer.strip_prefix("#/").ok_or_else(|| {
        SchemaError::UnresolvedRef(format!(
            "{pointer} (only local `#/...` references are supported)"
        ))
    })?;
    let mut cur = root;
    for raw_seg in rest.split('/') {
        let seg = unescape_json_pointer(raw_seg);
        cur = match cur {
            Value::Object(map) => map
                .get(&seg)
                .ok_or_else(|| SchemaError::UnresolvedRef(pointer.to_string()))?,
            Value::Array(arr) => {
                let idx: usize = seg
                    .parse()
                    .map_err(|_| SchemaError::UnresolvedRef(pointer.to_string()))?;
                arr.get(idx)
                    .ok_or_else(|| SchemaError::UnresolvedRef(pointer.to_string()))?
            }
            _ => return Err(SchemaError::UnresolvedRef(pointer.to_string())),
        };
    }
    Ok(cur)
}

fn unescape_json_pointer(seg: &str) -> String {
    if !seg.contains('~') {
        return seg.to_string();
    }
    let mut out = String::with_capacity(seg.len());
    let mut chars = seg.chars();
    while let Some(c) = chars.next() {
        if c == '~' {
            match chars.next() {
                Some('0') => out.push('~'),
                Some('1') => out.push('/'),
                Some(other) => {
                    out.push('~');
                    out.push(other);
                }
                None => out.push('~'),
            }
        } else {
            out.push(c);
        }
    }
    out
}
