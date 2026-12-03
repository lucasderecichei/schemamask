//! Byte-level NFA compiler for `SchemaIr` with strict RFC 8259 JSON syntax.

use std::collections::VecDeque;

use rustc_hash::{FxHashMap, FxHashSet};
use serde_json::Value;

use crate::byteset::{compute_minterms, ByteSet};
use crate::dfa::{try_compile_nfa_to_dfa, Dfa, DEAD_STATE};
use crate::error::SchemaError;
use crate::regex_nfa::{emit_pattern_json_string, StringPattern};
use crate::schema::{AdditionalPropsIr, CompileOptions, PropertyIr, SchemaIr};

/// A single state in the byte-level NFA.
#[derive(Clone, Debug, Default)]
pub(crate) struct NfaState {
    pub epsilons: Vec<u32>,
    pub transitions: Vec<(ByteSet, u32)>,
}

/// Byte-level Non-deterministic Finite Automaton over alphabet `0..=255`.
#[derive(Clone, Debug)]
pub(crate) struct Nfa {
    pub states: Vec<NfaState>,
    pub start: u32,
    pub accept: u32,
}

impl Nfa {
    pub fn new() -> Self {
        let mut nfa = Self {
            states: Vec::with_capacity(256),
            start: 0,
            accept: 1,
        };
        nfa.start = nfa.new_state();
        nfa.accept = nfa.new_state();
        nfa
    }

    #[inline]
    pub fn new_state(&mut self) -> u32 {
        let id = self.states.len() as u32;
        self.states.push(NfaState::default());
        id
    }

    #[inline]
    pub fn add_epsilon(&mut self, from: u32, to: u32) {
        self.states[from as usize].epsilons.push(to);
    }

    #[inline]
    pub fn add_transition(&mut self, from: u32, bytes: ByteSet, to: u32) {
        if !bytes.is_empty() {
            self.states[from as usize].transitions.push((bytes, to));
        }
    }

    #[inline]
    pub fn add_byte(&mut self, from: u32, b: u8, to: u32) {
        self.add_transition(from, ByteSet::singleton(b), to);
    }

    pub fn emit_literal(&mut self, from: u32, bytes: &[u8], to: u32) {
        let mut cur = from;
        for (idx, &b) in bytes.iter().enumerate() {
            let next = if idx + 1 == bytes.len() {
                to
            } else {
                self.new_state()
            };
            self.add_byte(cur, b, next);
            cur = next;
        }
        if bytes.is_empty() {
            self.add_epsilon(from, to);
        }
    }

    /// Emits `ws*` where `ws` is RFC 8259 whitespace: space, tab, LF, CR.
    pub fn emit_ws(&mut self, from: u32, to: u32) {
        let ws = ByteSet::from_bytes(b" \t\n\r");
        let loop_state = self.new_state();
        self.add_epsilon(from, loop_state);
        self.add_transition(loop_state, ws, loop_state);
        self.add_epsilon(loop_state, to);
    }

    /// Emits `ws , ws` between object entries or array items.
    pub fn emit_comma(&mut self, from: u32, to: u32) {
        let before_comma = self.new_state();
        let after_comma = self.new_state();
        self.emit_ws(from, before_comma);
        self.add_byte(before_comma, b',', after_comma);
        self.emit_ws(after_comma, to);
    }

    /// Emits `ws : ws` between object key and value.
    pub fn emit_colon(&mut self, from: u32, to: u32) {
        let before_colon = self.new_state();
        let after_colon = self.new_state();
        self.emit_ws(from, before_colon);
        self.add_byte(before_colon, b':', after_colon);
        self.emit_ws(after_colon, to);
    }
}

/// Compiles a `SchemaIr` into a byte-level `Nfa`.
pub(crate) fn build_nfa(ir: &SchemaIr, options: &CompileOptions) -> Result<Nfa, SchemaError> {
    let mut nfa = Nfa::new();
    let start = nfa.start;
    let accept = nfa.accept;

    if options.allow_root_whitespace {
        let val_start = nfa.new_state();
        let val_end = nfa.new_state();
        nfa.emit_ws(start, val_start);
        emit_ir(&mut nfa, ir, val_start, val_end, options)?;
        nfa.emit_ws(val_end, accept);
    } else {
        emit_ir(&mut nfa, ir, start, accept, options)?;
    }

    Ok(nfa)
}

fn emit_ir(
    nfa: &mut Nfa,
    ir: &SchemaIr,
    from: u32,
    to: u32,
    options: &CompileOptions,
) -> Result<(), SchemaError> {
    match ir {
        SchemaIr::Never => Ok(()),
        SchemaIr::Null => {
            nfa.emit_literal(from, b"null", to);
            Ok(())
        }
        SchemaIr::Boolean => {
            nfa.emit_literal(from, b"true", to);
            nfa.emit_literal(from, b"false", to);
            Ok(())
        }
        SchemaIr::Integer => {
            emit_integer(nfa, from, to);
            Ok(())
        }
        SchemaIr::Number => {
            emit_number(nfa, from, to, options);
            Ok(())
        }
        SchemaIr::String {
            min_length,
            max_length,
            patterns,
        } => emit_string(nfa, from, to, *min_length, *max_length, patterns, options),
        SchemaIr::Const(val) => emit_const(nfa, val, from, to, options),
        SchemaIr::Array {
            items,
            prefix_items,
            min_items,
            max_items,
        } => emit_array(
            nfa,
            items,
            prefix_items,
            *min_items,
            *max_items,
            from,
            to,
            options,
        ),
        SchemaIr::Object {
            properties,
            additional,
            min_properties,
            max_properties,
            unordered,
        } => emit_object(
            nfa,
            properties,
            additional,
            *min_properties,
            *max_properties,
            *unordered,
            from,
            to,
            options,
        ),
        SchemaIr::AnyOf(branches) => {
            for b in branches {
                emit_ir(nfa, b, from, to, options)?;
            }
            Ok(())
        }
    }
}

fn emit_integer(nfa: &mut Nfa, from: u32, to: u32) {
    let int_start = nfa.new_state();
    nfa.add_epsilon(from, int_start);
    nfa.add_byte(from, b'-', int_start);

    // `0` cannot be followed by further digits.
    nfa.add_byte(int_start, b'0', to);

    // `[1-9][0-9]*`
    let digits = nfa.new_state();
    nfa.add_transition(int_start, ByteSet::range(b'1', b'9'), digits);
    nfa.add_transition(digits, ByteSet::range(b'0', b'9'), digits);
    nfa.add_epsilon(digits, to);
}

fn emit_number(nfa: &mut Nfa, from: u32, to: u32, options: &CompileOptions) {
    let after_int = nfa.new_state();
    emit_integer(nfa, from, after_int);

    // Optional fractional part: `(\.[0-9]+)?`
    let after_frac = nfa.new_state();
    nfa.add_epsilon(after_int, after_frac);

    let dot = nfa.new_state();
    let frac_loop = nfa.new_state();
    nfa.add_byte(after_int, b'.', dot);
    nfa.add_transition(dot, ByteSet::range(b'0', b'9'), frac_loop);
    nfa.add_transition(frac_loop, ByteSet::range(b'0', b'9'), frac_loop);
    nfa.add_epsilon(frac_loop, after_frac);

    // Optional exponent part.
    nfa.add_epsilon(after_frac, to);

    let exp_sign = nfa.new_state();
    let exp_zeros = nfa.new_state();
    nfa.add_transition(after_frac, ByteSet::from_bytes(b"eE"), exp_sign);
    nfa.add_epsilon(exp_sign, exp_zeros);
    nfa.add_transition(exp_sign, ByteSet::from_bytes(b"+-"), exp_zeros);

    let d_all = ByteSet::range(b'0', b'9');
    if options.allow_unbounded_exponents {
        // Full RFC 8259 exponent: `[eE][+-]?[0-9]+`
        let exp_loop = nfa.new_state();
        nfa.add_transition(exp_zeros, d_all, exp_loop);
        nfa.add_transition(exp_loop, d_all, exp_loop);
        nfa.add_epsilon(exp_loop, to);
        return;
    }

    // Default: `([eE][+-]?0*([0-9]{1,2}|[12][0-9]{2}|30[0-8]))?`
    // Bounded to <= 308 so IEEE-754 f64 parsers (like serde_json) never fail with overflow.
    // Leading zeros in exponent (`e0`, `e005`).
    nfa.add_byte(exp_zeros, b'0', exp_zeros);
    nfa.add_byte(exp_zeros, b'0', to);

    let d_1_2 = ByteSet::range(b'1', b'2');
    let d_1_9 = ByteSet::range(b'1', b'9');

    // 1-digit (`[1-9]`) or 2-digit (`[1-9][0-9]`)
    let e1 = nfa.new_state();
    nfa.add_transition(exp_zeros, d_1_9, e1);
    nfa.add_epsilon(e1, to);
    nfa.add_transition(e1, d_all, to);

    // 3-digit `100..=299`
    let e3_12 = nfa.new_state();
    let e3_12_mid = nfa.new_state();
    nfa.add_transition(exp_zeros, d_1_2, e3_12);
    nfa.add_transition(e3_12, d_all, e3_12_mid);
    nfa.add_transition(e3_12_mid, d_all, to);

    // 3-digit `300..=308` or `3[1-9]` (2-digit) or `3` (1-digit)
    let e3_3 = nfa.new_state();
    let e3_30 = nfa.new_state();
    nfa.add_byte(exp_zeros, b'3', e3_3);
    nfa.add_byte(e3_3, b'0', e3_30);
    nfa.add_transition(e3_30, ByteSet::range(b'0', b'8'), to);

    // 3-digit `300..=308` already covered; `4..=9` 1-2 digits already covered by e1.
}

fn emit_string(
    nfa: &mut Nfa,
    from: u32,
    to: u32,
    min_length: Option<usize>,
    max_length: Option<usize>,
    patterns: &[StringPattern],
    options: &CompileOptions,
) -> Result<(), SchemaError> {
    if patterns.is_empty() {
        return emit_plain_string(nfa, from, to, min_length, max_length, options);
    }

    if patterns.len() == 1 && min_length.is_none() && max_length.is_none() {
        return emit_pattern_json_string(nfa, &patterns[0], from, to, options);
    }

    // Multiple patterns and/or minLength/maxLength: compile each constraint to a
    // byte-level string DFA and intersect them cleanly.
    let mut dfa_opts = options.clone();
    dfa_opts.allow_root_whitespace = false;

    let mut acc: Option<Dfa> = None;
    if min_length.is_some() || max_length.is_some() {
        let mut len_nfa = Nfa::new();
        let ls = len_nfa.start;
        let la = len_nfa.accept;
        emit_plain_string(&mut len_nfa, ls, la, min_length, max_length, options)?;
        let Some(dfa) = try_compile_nfa_to_dfa(&len_nfa, &dfa_opts)? else {
            return Ok(());
        };
        acc = Some(dfa);
    }

    for pat in patterns {
        let mut pat_nfa = Nfa::new();
        let ps = pat_nfa.start;
        let pa = pat_nfa.accept;
        emit_pattern_json_string(&mut pat_nfa, pat, ps, pa, options)?;
        let Some(pat_dfa) = try_compile_nfa_to_dfa(&pat_nfa, &dfa_opts)? else {
            return Ok(());
        };
        acc = match acc {
            None => Some(pat_dfa),
            Some(prev) => match prev.try_intersect(&pat_dfa, options.max_dfa_states)? {
                Some(inter) => Some(inter),
                None => return Ok(()),
            },
        };
    }

    if let Some(final_dfa) = acc {
        splice_dfa(nfa, &final_dfa, from, to);
    }
    Ok(())
}

fn splice_dfa(nfa: &mut Nfa, dfa: &Dfa, from: u32, to: u32) {
    let n = dfa.num_states() as usize;
    let base = nfa.states.len() as u32;
    nfa.states
        .resize_with(nfa.states.len() + n, NfaState::default);
    nfa.add_epsilon(from, base + dfa.start_state());

    let mut grouped: FxHashMap<u32, ByteSet> = FxHashMap::default();
    for s in 0..n {
        let su = s as u32;
        if dfa.is_accepting(su) {
            nfa.add_epsilon(base + su, to);
        }
        grouped.clear();
        let vb = dfa.valid_bytes_mask(su);
        let row = dfa.row(su);
        for (w_idx, &word) in vb.iter().enumerate() {
            let mut active = word;
            while active != 0 {
                let bit = active.trailing_zeros() as usize;
                active &= active - 1;
                let b = (w_idx * 64 + bit) as u8;
                let dest = row[b as usize];
                if dest != DEAD_STATE {
                    grouped.entry(dest).or_insert(ByteSet::EMPTY).insert(b);
                }
            }
        }
        for (&dest, &bs) in &grouped {
            nfa.add_transition(base + su, bs, base + dest);
        }
    }
}

fn emit_plain_string(
    nfa: &mut Nfa,
    from: u32,
    to: u32,
    min_length: Option<usize>,
    max_length: Option<usize>,
    options: &CompileOptions,
) -> Result<(), SchemaError> {
    if min_length.is_none() && max_length.is_none() {
        let body = nfa.new_state();
        nfa.add_byte(from, b'"', body);
        emit_single_json_char(nfa, body, body);
        nfa.add_byte(body, b'"', to);
        return Ok(());
    }

    let min = min_length.unwrap_or(0);
    let check_bound = max_length.unwrap_or(min);
    if check_bound > 4096 || min > options.max_dfa_states {
        return Err(SchemaError::InvalidSchema(format!(
            "bounded string length ({check_bound}) is too large for finite-state compilation"
        )));
    }

    let mut cur = nfa.new_state();
    nfa.add_byte(from, b'"', cur);

    for _ in 0..min {
        let next = nfa.new_state();
        emit_single_json_char(nfa, cur, next);
        cur = next;
    }

    match max_length {
        Some(max) => {
            for _ in min..max {
                nfa.add_byte(cur, b'"', to);
                let next = nfa.new_state();
                emit_single_json_char(nfa, cur, next);
                cur = next;
            }
            nfa.add_byte(cur, b'"', to);
        }
        None => {
            emit_single_json_char(nfa, cur, cur);
            nfa.add_byte(cur, b'"', to);
        }
    }

    Ok(())
}

/// Emits a single valid RFC 8259 JSON string character (1 Unicode scalar value):
/// - Unescaped ASCII `0x20..=0x7F` excluding `"` and `\`
/// - Valid UTF-8 2/3/4-byte sequences (no overlongs, no UTF-16 surrogates, <= U+10FFFF)
/// - Valid JSON escape `\"`, `\\`, `\/`, `\b`, `\f`, `\n`, `\r`, `\t`
/// - Valid `\uXXXX` BMP non-surrogate or valid `\uD8XX\uDCXX` surrogate pair
pub(crate) fn emit_single_json_char(nfa: &mut Nfa, from: u32, to: u32) {
    // 1. Unescaped ASCII: 0x20..=0x7F \ {'"', '\\'}
    let mut ascii = ByteSet::range(0x20, 0x7F);
    ascii.remove(b'"');
    ascii.remove(b'\\');
    nfa.add_transition(from, ascii, to);

    // 2. UTF-8 multi-byte sequences (RFC 3629)
    let cont1 = nfa.new_state();
    let cont2 = nfa.new_state();
    let cont3 = nfa.new_state();
    let utf8_cont = ByteSet::range(0x80, 0xBF);
    nfa.add_transition(cont1, utf8_cont, to);
    nfa.add_transition(cont2, utf8_cont, cont1);
    nfa.add_transition(cont3, utf8_cont, cont2);

    // 2-byte: C2..=DF 80..=BF
    nfa.add_transition(from, ByteSet::range(0xC2, 0xDF), cont1);

    // 3-byte:
    // - E0 A0..=BF 80..=BF
    let e0 = nfa.new_state();
    nfa.add_byte(from, 0xE0, e0);
    nfa.add_transition(e0, ByteSet::range(0xA0, 0xBF), cont1);
    // - E1..=EC | EE..=EF 80..=BF 80..=BF
    let mut e_mid = ByteSet::range(0xE1, 0xEC);
    e_mid = e_mid.union(ByteSet::range(0xEE, 0xEF));
    nfa.add_transition(from, e_mid, cont2);
    // - ED 80..=9F 80..=BF (excludes U+D800..=U+DFFF surrogates)
    let ed = nfa.new_state();
    nfa.add_byte(from, 0xED, ed);
    nfa.add_transition(ed, ByteSet::range(0x80, 0x9F), cont1);

    // 4-byte:
    // - F0 90..=BF 80..=BF 80..=BF
    let f0 = nfa.new_state();
    nfa.add_byte(from, 0xF0, f0);
    nfa.add_transition(f0, ByteSet::range(0x90, 0xBF), cont2);
    // - F1..=F3 80..=BF 80..=BF 80..=BF
    nfa.add_transition(from, ByteSet::range(0xF1, 0xF3), cont3);
    // - F4 80..=8F 80..=BF 80..=BF (<= U+10FFFF)
    let f4 = nfa.new_state();
    nfa.add_byte(from, 0xF4, f4);
    nfa.add_transition(f4, ByteSet::range(0x80, 0x8F), cont2);

    // 3. JSON Escapes
    let esc = nfa.new_state();
    nfa.add_byte(from, b'\\', esc);

    let simple_esc = ByteSet::from_bytes(b"\"\\/bfnrt");
    nfa.add_transition(esc, simple_esc, to);

    // `\uXXXX`
    let u1 = nfa.new_state();
    nfa.add_byte(esc, b'u', u1);

    let hex = ByteSet::range(b'0', b'9')
        .union(ByteSet::range(b'a', b'f'))
        .union(ByteSet::range(b'A', b'F'));
    let hex1 = nfa.new_state();
    let hex2 = nfa.new_state();
    let hex3 = nfa.new_state();
    nfa.add_transition(hex3, hex, hex2);
    nfa.add_transition(hex2, hex, hex1);
    nfa.add_transition(hex1, hex, to);

    // Non-surrogate first hex digit: 0-9, a-c, A-C, e-f, E-F
    let mut non_d_hex = hex;
    non_d_hex.remove(b'd');
    non_d_hex.remove(b'D');
    nfa.add_transition(u1, non_d_hex, hex3);

    // `d` / `D` branch:
    let u_d = nfa.new_state();
    nfa.add_transition(u1, ByteSet::from_bytes(b"dD"), u_d);
    // `\uD000`..`\uD7FF`
    nfa.add_transition(u_d, ByteSet::range(b'0', b'7'), hex2);

    // Valid UTF-16 surrogate pair: `\uD[89abAB]XX\uD[cdefCDEF]XX`
    let hs_h2 = nfa.new_state();
    let hs_h1 = nfa.new_state();
    let hs_bs = nfa.new_state();
    let hs_u = nfa.new_state();
    let ls_d1 = nfa.new_state();
    let ls_d2 = nfa.new_state();

    nfa.add_transition(u_d, ByteSet::from_bytes(b"89abAB"), hs_h2);
    nfa.add_transition(hs_h2, hex, hs_h1);
    nfa.add_transition(hs_h1, hex, hs_bs);
    nfa.add_byte(hs_bs, b'\\', hs_u);
    nfa.add_byte(hs_u, b'u', ls_d1);
    nfa.add_transition(ls_d1, ByteSet::from_bytes(b"dD"), ls_d2);
    nfa.add_transition(ls_d2, ByteSet::from_bytes(b"cdefCDEF"), hex2);
}

fn emit_const(
    nfa: &mut Nfa,
    val: &Value,
    from: u32,
    to: u32,
    options: &CompileOptions,
) -> Result<(), SchemaError> {
    match val {
        Value::Null => {
            nfa.emit_literal(from, b"null", to);
            Ok(())
        }
        Value::Bool(b) => {
            nfa.emit_literal(from, if *b { b"true" } else { b"false" }, to);
            Ok(())
        }
        Value::Number(n) => {
            let s = n.to_string();
            nfa.emit_literal(from, s.as_bytes(), to);
            Ok(())
        }
        Value::String(s) => {
            let encoded = serde_json::to_string(s)?;
            nfa.emit_literal(from, encoded.as_bytes(), to);
            Ok(())
        }
        Value::Array(arr) => {
            let start_ws = nfa.new_state();
            nfa.add_byte(from, b'[', start_ws);
            let mut cur = nfa.new_state();
            nfa.emit_ws(start_ws, cur);
            for (idx, item) in arr.iter().enumerate() {
                let item_start = if idx == 0 {
                    cur
                } else {
                    let s = nfa.new_state();
                    nfa.emit_comma(cur, s);
                    s
                };
                let next = nfa.new_state();
                emit_const(nfa, item, item_start, next, options)?;
                cur = next;
            }
            let end_ws = nfa.new_state();
            nfa.emit_ws(cur, end_ws);
            nfa.add_byte(end_ws, b']', to);
            Ok(())
        }
        Value::Object(map) => {
            let props: Vec<PropertyIr> = map
                .iter()
                .map(|(k, v)| PropertyIr {
                    name: k.clone(),
                    required: true,
                    schema: SchemaIr::Const(v.clone()),
                })
                .collect();
            let unordered = props.len() <= options.max_unordered_properties && props.len() <= 5;
            emit_object(
                nfa,
                &props,
                &AdditionalPropsIr::Forbid { explicit: true },
                None,
                None,
                unordered,
                from,
                to,
                options,
            )
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_array(
    nfa: &mut Nfa,
    items: &SchemaIr,
    prefix_items: &[SchemaIr],
    min_items: usize,
    max_items: Option<usize>,
    from: u32,
    to: u32,
    options: &CompileOptions,
) -> Result<(), SchemaError> {
    if let Some(max) = max_items {
        if min_items > max {
            return Ok(());
        }
        if max > 4096 {
            return Err(SchemaError::InvalidSchema(format!(
                "bounded array maxItems ({max}) is too large for finite-state compilation"
            )));
        }
    }
    if min_items > 4096 {
        return Err(SchemaError::InvalidSchema(format!(
            "array minItems ({min_items}) is too large for finite-state compilation"
        )));
    }

    let open = nfa.new_state();
    nfa.add_byte(from, b'[', open);
    let pos0 = nfa.new_state();
    nfa.emit_ws(open, pos0);

    // Pre-build closing `ws ]` state.
    let close_ws = nfa.new_state();
    nfa.add_byte(close_ws, b']', to);

    let emit_close = |nfa: &mut Nfa, state: u32| {
        nfa.emit_ws(state, close_ws);
    };

    // Determine finite rollout count before entering unbounded tail.
    let rollout_limit = match max_items {
        Some(max) => max,
        None => prefix_items.len().max(min_items),
    };

    let mut cur = pos0;
    for idx in 0..rollout_limit {
        if idx >= min_items {
            emit_close(nfa, cur);
        }

        let elem_schema = if idx < prefix_items.len() {
            &prefix_items[idx]
        } else {
            items
        };
        if elem_schema.is_never() {
            // Cannot emit element `idx` or any further element.
            return Ok(());
        }

        let elem_start = if idx == 0 {
            cur
        } else {
            let s = nfa.new_state();
            nfa.emit_comma(cur, s);
            s
        };
        let next = nfa.new_state();
        emit_ir(nfa, elem_schema, elem_start, next, options)?;
        cur = next;
    }

    // At `cur`, we have emitted `rollout_limit` elements (>= min_items and >= prefix_items.len()).
    emit_close(nfa, cur);

    if max_items.is_none() && !items.is_never() {
        // Unbounded tail: `(ws , ws items)*`
        if rollout_limit == 0 {
            // First element has no comma, subsequent elements have comma.
            let tail = nfa.new_state();
            emit_ir(nfa, items, cur, tail, options)?;
            emit_close(nfa, tail);
            let next_elem = nfa.new_state();
            nfa.emit_comma(tail, next_elem);
            emit_ir(nfa, items, next_elem, tail, options)?;
        } else {
            let next_elem = nfa.new_state();
            nfa.emit_comma(cur, next_elem);
            emit_ir(nfa, items, next_elem, cur, options)?;
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn emit_object(
    nfa: &mut Nfa,
    properties: &[PropertyIr],
    additional: &AdditionalPropsIr,
    min_properties: Option<usize>,
    max_properties: Option<usize>,
    unordered: bool,
    from: u32,
    to: u32,
    options: &CompileOptions,
) -> Result<(), SchemaError> {
    let min_props = min_properties.unwrap_or(0);
    if let Some(max) = max_properties {
        if min_props > max {
            return Ok(());
        }
        if max > 4096 {
            return Err(SchemaError::InvalidSchema(format!(
                "object maxProperties ({max}) is too large for finite-state compilation"
            )));
        }
    }
    if min_props > 4096 {
        return Err(SchemaError::InvalidSchema(format!(
            "object minProperties ({min_props}) is too large for finite-state compilation"
        )));
    }

    let open = nfa.new_state();
    nfa.add_byte(from, b'{', open);
    let body_start = nfa.new_state();
    nfa.emit_ws(open, body_start);

    let close_ws = nfa.new_state();
    nfa.add_byte(close_ws, b'}', to);

    // Prebuild encoded keys for properties.
    let encoded_keys: Vec<Vec<u8>> = properties
        .iter()
        .map(|p| serde_json::to_string(&p.name).map(String::into_bytes))
        .collect::<Result<Vec<_>, _>>()?;

    // Precompute `ValidJsonString \ KnownKeys` NFA template if additionalProperties are allowed.
    let other_key_template = additional
        .allowed_schema()
        .map(|_| build_other_key_template(&encoded_keys));

    if properties.is_empty() {
        return emit_object_empty_props(
            nfa,
            additional,
            other_key_template.as_ref(),
            min_props,
            max_properties,
            body_start,
            close_ws,
            options,
        );
    }

    if unordered && properties.len() <= 5 {
        emit_object_unordered(
            nfa,
            properties,
            &encoded_keys,
            additional,
            other_key_template.as_ref(),
            min_props,
            max_properties,
            body_start,
            close_ws,
            options,
        )
    } else {
        emit_object_ordered(
            nfa,
            properties,
            &encoded_keys,
            additional,
            other_key_template.as_ref(),
            min_props,
            max_properties,
            body_start,
            close_ws,
            options,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_object_empty_props(
    nfa: &mut Nfa,
    additional: &AdditionalPropsIr,
    other_key_template: Option<&Nfa>,
    min_props: usize,
    max_props: Option<usize>,
    body_start: u32,
    close_ws: u32,
    options: &CompileOptions,
) -> Result<(), SchemaError> {
    let Some(add_schema) = additional.allowed_schema() else {
        if min_props == 0 {
            nfa.emit_ws(body_start, close_ws);
        }
        return Ok(());
    };

    if min_props == 0 && max_props.is_none() {
        nfa.emit_ws(body_start, close_ws);
        let after_first = nfa.new_state();
        emit_additional_kv(
            nfa,
            other_key_template.unwrap(),
            add_schema,
            body_start,
            after_first,
            options,
        )?;
        nfa.emit_ws(after_first, close_ws);

        let after_comma = nfa.new_state();
        nfa.emit_comma(after_first, after_comma);
        emit_additional_kv(
            nfa,
            other_key_template.unwrap(),
            add_schema,
            after_comma,
            after_first,
            options,
        )?;
        return Ok(());
    }

    let rollout_limit = max_props.unwrap_or(min_props);
    let mut cur = body_start;
    for idx in 0..rollout_limit {
        if idx >= min_props {
            nfa.emit_ws(cur, close_ws);
        }
        let kv_start = if idx == 0 {
            cur
        } else {
            let s = nfa.new_state();
            nfa.emit_comma(cur, s);
            s
        };
        let next = nfa.new_state();
        emit_additional_kv(
            nfa,
            other_key_template.unwrap(),
            add_schema,
            kv_start,
            next,
            options,
        )?;
        cur = next;
    }

    nfa.emit_ws(cur, close_ws);
    if max_props.is_none() {
        let after_comma = nfa.new_state();
        nfa.emit_comma(cur, after_comma);
        emit_additional_kv(
            nfa,
            other_key_template.unwrap(),
            add_schema,
            after_comma,
            cur,
            options,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn emit_object_unordered(
    nfa: &mut Nfa,
    properties: &[PropertyIr],
    encoded_keys: &[Vec<u8>],
    additional: &AdditionalPropsIr,
    other_key_template: Option<&Nfa>,
    min_props: usize,
    max_props: Option<usize>,
    body_start: u32,
    close_ws: u32,
    options: &CompileOptions,
) -> Result<(), SchemaError> {
    let k = properties.len();
    let num_masks = 1usize << k;
    let mut req_mask = 0usize;
    for (i, p) in properties.iter().enumerate() {
        if p.required {
            req_mask |= 1 << i;
        }
    }

    // Fast path when `additional` is Forbid or when no min/maxProperties count tracking is needed.
    if additional.is_forbid() || (min_props == 0 && max_props.is_none()) {
        let mask0_emitted = nfa.new_state();
        let mut mask_states = vec![0u32; num_masks];
        mask_states[0] = mask0_emitted;
        for st in mask_states.iter_mut().skip(1) {
            *st = nfa.new_state();
        }

        let state_for = |mask: usize, has_emitted: bool| -> u32 {
            if mask == 0 && !has_emitted {
                body_start
            } else {
                mask_states[mask]
            }
        };

        let mut pairs = Vec::with_capacity(num_masks + 1);
        pairs.push((0usize, false));
        if additional.allowed_schema().is_some() {
            pairs.push((0usize, true));
        }
        for m in 1..num_masks {
            pairs.push((m, true));
        }

        for (mask, has_emitted) in pairs {
            let pop = mask.count_ones() as usize;
            if max_props.is_some_and(|mx| pop > mx) {
                continue;
            }
            let cur = state_for(mask, has_emitted);

            if (mask & req_mask) == req_mask
                && (!additional.is_forbid()
                    || (pop >= min_props && max_props.is_none_or(|mx| pop <= mx)))
            {
                nfa.emit_ws(cur, close_ws);
            }

            if !additional.is_forbid() || max_props.is_none_or(|mx| pop < mx) {
                for (i, prop) in properties.iter().enumerate() {
                    if (mask & (1 << i)) != 0 {
                        continue;
                    }
                    let kv_start = if has_emitted {
                        let s = nfa.new_state();
                        nfa.emit_comma(cur, s);
                        s
                    } else {
                        cur
                    };
                    let target = mask_states[mask | (1 << i)];
                    emit_property_kv(
                        nfa,
                        &encoded_keys[i],
                        &prop.schema,
                        kv_start,
                        target,
                        options,
                    )?;
                }
            }

            if let Some(add_schema) = additional.allowed_schema() {
                let kv_start = if has_emitted {
                    let s = nfa.new_state();
                    nfa.emit_comma(cur, s);
                    s
                } else {
                    cur
                };
                let target = mask_states[mask];
                emit_additional_kv(
                    nfa,
                    other_key_template.unwrap(),
                    add_schema,
                    kv_start,
                    target,
                    options,
                )?;
            }
        }
        return Ok(());
    }

    // Track `(mask, count)` when `additionalProperties` is allowed and `minProperties`/`maxProperties` are set.
    let count_limit = max_props.unwrap_or_else(|| min_props.max(1));
    let stride = count_limit + 1;
    let mut states = vec![0u32; num_masks * stride];
    for mask in 0..num_masks {
        let min_c = mask.count_ones() as usize;
        for c in min_c..=count_limit {
            states[mask * stride + c] = if mask == 0 && c == 0 {
                body_start
            } else {
                nfa.new_state()
            };
        }
    }

    for mask in 0..num_masks {
        let min_c = mask.count_ones() as usize;
        for count in min_c..=count_limit {
            let cur = states[mask * stride + count];
            let has_emitted = count > 0;

            if (mask & req_mask) == req_mask
                && count >= min_props
                && max_props.is_none_or(|mx| count <= mx)
            {
                nfa.emit_ws(cur, close_ws);
            }

            if max_props.is_none_or(|mx| count < mx) {
                let next_c = if max_props.is_some() {
                    count + 1
                } else {
                    (count + 1).min(count_limit)
                };

                for (i, prop) in properties.iter().enumerate() {
                    if (mask & (1 << i)) != 0 {
                        continue;
                    }
                    let kv_start = if has_emitted {
                        let s = nfa.new_state();
                        nfa.emit_comma(cur, s);
                        s
                    } else {
                        cur
                    };
                    let target = states[(mask | (1 << i)) * stride + next_c];
                    emit_property_kv(
                        nfa,
                        &encoded_keys[i],
                        &prop.schema,
                        kv_start,
                        target,
                        options,
                    )?;
                }

                if let Some(add_schema) = additional.allowed_schema() {
                    let kv_start = if has_emitted {
                        let s = nfa.new_state();
                        nfa.emit_comma(cur, s);
                        s
                    } else {
                        cur
                    };
                    let target = states[mask * stride + next_c];
                    emit_additional_kv(
                        nfa,
                        other_key_template.unwrap(),
                        add_schema,
                        kv_start,
                        target,
                        options,
                    )?;
                }
            }
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn emit_object_ordered(
    nfa: &mut Nfa,
    properties: &[PropertyIr],
    encoded_keys: &[Vec<u8>],
    additional: &AdditionalPropsIr,
    other_key_template: Option<&Nfa>,
    min_props: usize,
    max_props: Option<usize>,
    body_start: u32,
    close_ws: u32,
    options: &CompileOptions,
) -> Result<(), SchemaError> {
    let k = properties.len();
    if min_props == 0 && max_props.is_none() {
        let mut states = vec![[0u32; 2]; k + 1];
        states[0][0] = body_start;
        states[0][1] = nfa.new_state();
        for slot in states.iter_mut().skip(1) {
            slot[0] = nfa.new_state();
            slot[1] = nfa.new_state();
        }

        for idx in 0..k {
            for has_emitted in [false, true] {
                if idx == 0 && has_emitted && additional.is_forbid() {
                    continue;
                }
                let cur = states[idx][has_emitted as usize];

                let kv_start = if has_emitted {
                    let s = nfa.new_state();
                    nfa.emit_comma(cur, s);
                    s
                } else {
                    cur
                };
                emit_property_kv(
                    nfa,
                    &encoded_keys[idx],
                    &properties[idx].schema,
                    kv_start,
                    states[idx + 1][1],
                    options,
                )?;

                if !properties[idx].required {
                    nfa.add_epsilon(cur, states[idx + 1][has_emitted as usize]);
                }

                if let Some(add_schema) = additional.allowed_schema() {
                    let add_start = if has_emitted {
                        let s = nfa.new_state();
                        nfa.emit_comma(cur, s);
                        s
                    } else {
                        cur
                    };
                    emit_additional_kv(
                        nfa,
                        other_key_template.unwrap(),
                        add_schema,
                        add_start,
                        states[idx][1],
                        options,
                    )?;
                }
            }
        }

        for has_emitted in [false, true] {
            let cur = states[k][has_emitted as usize];
            nfa.emit_ws(cur, close_ws);
            if let Some(add_schema) = additional.allowed_schema() {
                let add_start = if has_emitted {
                    let s = nfa.new_state();
                    nfa.emit_comma(cur, s);
                    s
                } else {
                    cur
                };
                emit_additional_kv(
                    nfa,
                    other_key_template.unwrap(),
                    add_schema,
                    add_start,
                    states[k][1],
                    options,
                )?;
            }
        }
        return Ok(());
    }

    let count_limit = max_props.unwrap_or_else(|| min_props.max(1));
    let stride = count_limit + 1;
    let mut states = vec![0u32; (k + 1) * stride];
    for idx in 0..=k {
        for c in 0..=count_limit {
            states[idx * stride + c] = if idx == 0 && c == 0 {
                body_start
            } else {
                nfa.new_state()
            };
        }
    }

    for idx in 0..k {
        for count in 0..=count_limit {
            let cur = states[idx * stride + count];
            let has_emitted = count > 0;

            if max_props.is_none_or(|mx| count < mx) {
                let next_c = if max_props.is_some() {
                    count + 1
                } else {
                    (count + 1).min(count_limit)
                };

                let kv_start = if has_emitted {
                    let s = nfa.new_state();
                    nfa.emit_comma(cur, s);
                    s
                } else {
                    cur
                };
                emit_property_kv(
                    nfa,
                    &encoded_keys[idx],
                    &properties[idx].schema,
                    kv_start,
                    states[(idx + 1) * stride + next_c],
                    options,
                )?;

                if let Some(add_schema) = additional.allowed_schema() {
                    let add_start = if has_emitted {
                        let s = nfa.new_state();
                        nfa.emit_comma(cur, s);
                        s
                    } else {
                        cur
                    };
                    emit_additional_kv(
                        nfa,
                        other_key_template.unwrap(),
                        add_schema,
                        add_start,
                        states[idx * stride + next_c],
                        options,
                    )?;
                }
            }

            if !properties[idx].required {
                nfa.add_epsilon(cur, states[(idx + 1) * stride + count]);
            }
        }
    }

    for count in 0..=count_limit {
        let cur = states[k * stride + count];
        let has_emitted = count > 0;
        if count >= min_props && max_props.is_none_or(|mx| count <= mx) {
            nfa.emit_ws(cur, close_ws);
        }
        if max_props.is_none_or(|mx| count < mx) {
            if let Some(add_schema) = additional.allowed_schema() {
                let next_c = if max_props.is_some() {
                    count + 1
                } else {
                    (count + 1).min(count_limit)
                };
                let add_start = if has_emitted {
                    let s = nfa.new_state();
                    nfa.emit_comma(cur, s);
                    s
                } else {
                    cur
                };
                emit_additional_kv(
                    nfa,
                    other_key_template.unwrap(),
                    add_schema,
                    add_start,
                    states[k * stride + next_c],
                    options,
                )?;
            }
        }
    }

    Ok(())
}

fn emit_property_kv(
    nfa: &mut Nfa,
    encoded_key: &[u8],
    val_schema: &SchemaIr,
    from: u32,
    to: u32,
    options: &CompileOptions,
) -> Result<(), SchemaError> {
    let after_key = nfa.new_state();
    let val_start = nfa.new_state();
    nfa.emit_literal(from, encoded_key, after_key);
    nfa.emit_colon(after_key, val_start);
    emit_ir(nfa, val_schema, val_start, to, options)
}

fn emit_additional_kv(
    nfa: &mut Nfa,
    other_key_template: &Nfa,
    val_schema: &SchemaIr,
    from: u32,
    to: u32,
    options: &CompileOptions,
) -> Result<(), SchemaError> {
    let after_key = nfa.new_state();
    let val_start = nfa.new_state();
    splice_nfa(nfa, other_key_template, from, after_key);
    nfa.emit_colon(after_key, val_start);
    emit_ir(nfa, val_schema, val_start, to, options)
}

fn splice_nfa(target: &mut Nfa, template: &Nfa, from: u32, to: u32) {
    let base = target.states.len() as u32;
    target.states.reserve(template.states.len());
    for st in &template.states {
        target.states.push(NfaState {
            epsilons: st.epsilons.iter().map(|&e| base + e).collect(),
            transitions: st
                .transitions
                .iter()
                .map(|&(bs, dest)| (bs, base + dest))
                .collect(),
        });
    }
    target.add_epsilon(from, base + template.start);
    target.add_epsilon(base + template.accept, to);
}

/// Builds a compact NFA template accepting any valid RFC 8259 JSON string
/// NOT equal to any of `encoded_keys`.
fn build_other_key_template(encoded_keys: &[Vec<u8>]) -> Nfa {
    let mut str_nfa = Nfa::new();
    let body = str_nfa.new_state();
    str_nfa.add_byte(str_nfa.start, b'"', body);
    emit_single_json_char(&mut str_nfa, body, body);
    str_nfa.add_byte(body, b'"', str_nfa.accept);

    if encoded_keys.is_empty() {
        return str_nfa;
    }

    // Build deterministic trie for `encoded_keys`.
    let mut trie_next: Vec<FxHashMap<u8, usize>> = vec![FxHashMap::default()];
    let mut trie_accept: Vec<bool> = vec![false];
    for key in encoded_keys {
        let mut node = 0usize;
        for &b in key {
            let next = if let Some(&existing) = trie_next[node].get(&b) {
                existing
            } else {
                let id = trie_next.len();
                trie_next.push(FxHashMap::default());
                trie_accept.push(false);
                trie_next[node].insert(b, id);
                id
            };
            node = next;
        }
        trie_accept[node] = true;
    }

    // Determinise `str_nfa` (tiny ~12-state DFA).
    let str_dfa = determinise_small_nfa(&str_nfa);

    // Product BFS: `(str_state, Option<trie_state>)`.
    let mut prod_map: FxHashMap<(usize, Option<usize>), u32> = FxHashMap::default();
    let mut queue: VecDeque<(usize, Option<usize>)> = VecDeque::new();
    let mut out = Nfa::new();

    let init_pair = (str_dfa.start, Some(0usize));
    let init_id = out.new_state();
    prod_map.insert(init_pair, init_id);
    out.add_epsilon(out.start, init_id);
    queue.push_back(init_pair);

    while let Some(pair @ (s_str, opt_tk)) = queue.pop_front() {
        let cur_id = prod_map[&pair];
        let is_str_acc = str_dfa.accept[s_str];
        let is_known_acc = opt_tk.is_some_and(|tk| trie_accept[tk]);
        if is_str_acc && !is_known_acc {
            out.add_epsilon(cur_id, out.accept);
        }

        // Partition bytes into minterms based on `str_dfa.trans[s_str]` and `trie_next[tk]`.
        let mut sets = Vec::new();
        for &(bs, _) in &str_dfa.trans[s_str] {
            sets.push(bs);
        }
        if let Some(tk) = opt_tk {
            for &b in trie_next[tk].keys() {
                sets.push(ByteSet::singleton(b));
            }
        }
        for m in compute_minterms(&sets) {
            let rep = m.first_byte().unwrap();
            let Some(next_str) = str_dfa.trans[s_str]
                .iter()
                .find(|(bs, _)| bs.contains(rep))
                .map(|&(_, dest)| dest)
            else {
                continue;
            };
            let next_tk = opt_tk.and_then(|tk| trie_next[tk].get(&rep).copied());
            let next_pair = (next_str, next_tk);
            let next_id = if let Some(&id) = prod_map.get(&next_pair) {
                id
            } else {
                let id = out.new_state();
                prod_map.insert(next_pair, id);
                queue.push_back(next_pair);
                id
            };
            out.add_transition(cur_id, m, next_id);
        }
    }

    out
}

struct SmallDfa {
    trans: Vec<Vec<(ByteSet, usize)>>,
    accept: Vec<bool>,
    start: usize,
}

/// Helper to determinise a tiny NFA (used only for `ValidJsonString`).
fn determinise_small_nfa(nfa: &Nfa) -> SmallDfa {
    let eps_closure = |seeds: &[u32]| -> Vec<u32> {
        let mut visited = FxHashSet::default();
        let mut stack: Vec<u32> = seeds.to_vec();
        while let Some(s) = stack.pop() {
            if visited.insert(s) {
                for &e in &nfa.states[s as usize].epsilons {
                    stack.push(e);
                }
            }
        }
        let mut out: Vec<u32> = visited.into_iter().collect();
        out.sort_unstable();
        out
    };

    let mut state_map: FxHashMap<Vec<u32>, usize> = FxHashMap::default();
    let mut queue: VecDeque<Vec<u32>> = VecDeque::new();
    let mut trans: Vec<Vec<(ByteSet, usize)>> = Vec::new();
    let mut accept: Vec<bool> = Vec::new();

    let start_set = eps_closure(&[nfa.start]);
    state_map.insert(start_set.clone(), 0);
    accept.push(start_set.contains(&nfa.accept));
    trans.push(Vec::new());
    queue.push_back(start_set);

    while let Some(cur_set) = queue.pop_front() {
        let cur_id = state_map[&cur_set];
        let mut sets = Vec::new();
        for &s in &cur_set {
            for &(bs, _) in &nfa.states[s as usize].transitions {
                sets.push(bs);
            }
        }
        for m in compute_minterms(&sets) {
            let rep = m.first_byte().unwrap();
            let mut next_seeds = Vec::new();
            for &s in &cur_set {
                for &(bs, dest) in &nfa.states[s as usize].transitions {
                    if bs.contains(rep) {
                        next_seeds.push(dest);
                    }
                }
            }
            let next_set = eps_closure(&next_seeds);
            if next_set.is_empty() {
                continue;
            }
            let next_id = if let Some(&id) = state_map.get(&next_set) {
                id
            } else {
                let id = trans.len();
                state_map.insert(next_set.clone(), id);
                accept.push(next_set.contains(&nfa.accept));
                trans.push(Vec::new());
                queue.push_back(next_set);
                id
            };
            trans[cur_id].push((m, next_id));
        }
    }

    SmallDfa {
        trans,
        accept,
        start: 0,
    }
}
