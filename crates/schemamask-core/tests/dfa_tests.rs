use schemamask_core::{compile_schema_str, CompileOptions, SchemaError, DEAD_STATE};
use std::collections::VecDeque;

fn compile_default(schema: &str) -> schemamask_core::Dfa {
    compile_schema_str(schema, &CompileOptions::default()).expect("schema should compile")
}

/// Verifies structural invariants of every compiled DFA:
/// - `start_state() == 0`
/// - Every live state `0..num_states` is reachable from `0` and co-reachable to an accepting state.
/// - `valid_bytes_mask` agrees 100% with the flat transition table.
fn assert_dfa_invariants(dfa: &schemamask_core::Dfa) {
    let n = dfa.num_states() as usize;
    assert!(n > 0);
    assert_eq!(dfa.start_state(), 0);

    let mut reachable = vec![false; n];
    let mut rev = vec![Vec::<usize>::new(); n];
    let mut q = VecDeque::new();
    reachable[0] = true;
    q.push_back(0usize);

    while let Some(s) = q.pop_front() {
        let vb = dfa.valid_bytes_mask(s as u32);
        for b in 0..=255u8 {
            let next = dfa.step(s as u32, b);
            let mask_has = (vb[(b >> 6) as usize] & (1u64 << (b & 63))) != 0;
            if next != DEAD_STATE {
                assert!(
                    mask_has,
                    "valid_bytes_mask missing byte {b:#x} at state {s}"
                );
                let nu = next as usize;
                assert!(nu < n);
                rev[nu].push(s);
                if !reachable[nu] {
                    reachable[nu] = true;
                    q.push_back(nu);
                }
            } else {
                assert!(!mask_has, "valid_bytes_mask extra byte {b:#x} at state {s}");
            }
        }
    }
    assert!(
        reachable.iter().all(|&r| r),
        "DFA contains unreachable states"
    );

    let mut co_reachable = vec![false; n];
    for (s, cr) in co_reachable.iter_mut().enumerate() {
        if dfa.is_accepting(s as u32) {
            *cr = true;
            q.push_back(s);
        }
    }
    while let Some(t) = q.pop_front() {
        for &p in &rev[t] {
            if !co_reachable[p] {
                co_reachable[p] = true;
                q.push_back(p);
            }
        }
    }
    assert!(
        co_reachable.iter().all(|&cr| cr),
        "DFA contains dead (non-co-reachable) states"
    );
}

#[test]
fn test_primitives_and_rfc8259_numbers() {
    let dfa_null = compile_default(r#"{"type": "null"}"#);
    assert_dfa_invariants(&dfa_null);
    assert!(dfa_null.accepts_str("null"));
    assert!(dfa_null.accepts_str("  null \n"));
    assert!(!dfa_null.accepts_str(""));
    assert!(!dfa_null.accepts_str("NULL"));
    assert!(!dfa_null.accepts_str("true"));

    let dfa_bool = compile_default(r#"{"type": "boolean"}"#);
    assert_dfa_invariants(&dfa_bool);
    assert!(dfa_bool.accepts_str("true"));
    assert!(dfa_bool.accepts_str("false"));
    assert!(!dfa_bool.accepts_str("True"));
    assert!(!dfa_bool.accepts_str("1"));

    let dfa_int = compile_default(r#"{"type": "integer"}"#);
    assert_dfa_invariants(&dfa_int);
    for ok in ["0", "-0", "1", "42", "-9876543210"] {
        assert!(dfa_int.accepts_str(ok), "expected integer accept: {ok}");
    }
    for bad in [
        "01", "-01", "00", "+1", "--1", "1.0", "1e2", ".5", "1.", "-", "",
    ] {
        assert!(!dfa_int.accepts_str(bad), "expected integer reject: {bad}");
    }

    let dfa_num = compile_default(r#"{"type": "number"}"#);
    assert_dfa_invariants(&dfa_num);
    for ok in [
        "0", "-0", "42", "3.14159", "-0.001", "1e10", "1E-5", "2.5e+08", "1e00",
    ] {
        assert!(dfa_num.accepts_str(ok), "expected number accept: {ok}");
    }
    for bad in [
        "01", "-01", ".5", "1.", "1e", "1e+", "1e-", "+1", "NaN", "Infinity", "1e309", "1e999",
    ] {
        assert!(!dfa_num.accepts_str(bad), "expected number reject: {bad}");
    }
    assert!(dfa_num.accepts_str("1e308"));
    assert!(dfa_num.accepts_str("1e-308"));

    let unbounded_opts = CompileOptions {
        allow_unbounded_exponents: true,
        ..CompileOptions::default()
    };
    let dfa_unbounded = compile_schema_str(r#"{"type": "number"}"#, &unbounded_opts)
        .expect("schema should compile");
    assert_dfa_invariants(&dfa_unbounded);
    for ok in ["1e308", "1e309", "1e999", "1E-500", "2.5e+12345", "1e00"] {
        assert!(
            dfa_unbounded.accepts_str(ok),
            "expected unbounded exponent accept: {ok}"
        );
    }
    for bad in [
        "01", "-01", ".5", "1.", "1e", "1e+", "1e-", "+1", "NaN", "Infinity",
    ] {
        assert!(
            !dfa_unbounded.accepts_str(bad),
            "expected unbounded exponent reject: {bad}"
        );
    }
}

#[test]
fn test_string_escapes_and_utf8_bytes() {
    let dfa = compile_default(r#"{"type": "string"}"#);
    assert_dfa_invariants(&dfa);

    // Valid ASCII, escapes, surrogate pairs, multi-byte UTF-8.
    for ok in [
        r#""""#,
        r#""hello world""#,
        r#""escaped \" \\ \/ \b \f \n \r \t""#,
        r#""\u0041\u00e9\uD7FF""#,
        r#""\uD83D\uDE00""#,
        r#""café 日本語 😀""#,
    ] {
        assert!(dfa.accepts_str(ok), "expected string accept: {ok}");
    }

    // Invalid escapes and lone surrogates.
    for bad in [
        r#""unclosed"#,
        r#"no_quotes"#,
        r#""\x41""#,
        r#""\a""#,
        r#""\'""#,
        r#""\u123""#,
        r#""\u123g""#,
        r#""\uD800""#,
        r#""\uDFFF""#,
        r#""\uD800\u0041""#,
        r#""\uDC00\uD800""#,
        "\"raw\nnewline\"",
        "\"raw\ttab\"",
        "\"raw\x00nul\"",
        "\"raw\x1Fctrl\"",
    ] {
        assert!(!dfa.accepts_str(bad), "expected string reject: {bad}");
    }

    // Invalid raw UTF-8 byte sequences inside quotes.
    let invalid_utf8_cases: &[&[u8]] = &[
        &[b'"', 0x80, b'"'],                   // orphan continuation byte
        &[b'"', 0xC0, 0xAF, b'"'],             // overlong 2-byte
        &[b'"', 0xE0, 0x80, 0xAF, b'"'],       // overlong 3-byte
        &[b'"', 0xED, 0xA0, 0x80, b'"'],       // UTF-16 surrogate in UTF-8
        &[b'"', 0xF0, 0x80, 0x80, 0xAF, b'"'], // overlong 4-byte
        &[b'"', 0xF4, 0x90, 0x80, 0x80, b'"'], // > U+10FFFF
        &[b'"', 0xF0, 0x9F, b'"'],             // truncated 4-byte
    ];
    for bytes in invalid_utf8_cases {
        assert!(
            !dfa.accepts_bytes(bytes),
            "expected invalid UTF-8 reject: {bytes:02x?}"
        );
    }

    // Valid partial UTF-8 token step-by-step (`😀` = F0 9F 98 80).
    let mut st = dfa.start_state();
    for &b in &[b'"', 0xF0, 0x9F] {
        st = dfa.step(st, b);
        assert_ne!(st, DEAD_STATE);
    }
    assert!(!dfa.is_accepting(st));
    for &b in &[0x98, 0x80, b'"'] {
        st = dfa.step(st, b);
        assert_ne!(st, DEAD_STATE);
    }
    assert!(dfa.is_accepting(st));
}

#[test]
fn test_objects_required_and_additional_properties() {
    let schema = r#"{
        "type": "object",
        "properties": {
            "id": {"type": "integer"},
            "name": {"type": "string"},
            "active": {"type": "boolean"}
        },
        "required": ["id", "name"]
    }"#;
    let dfa = compile_default(schema);
    assert_dfa_invariants(&dfa);

    // Arbitrary key order & optional omission.
    assert!(dfa.accepts_str(r#"{"id": 1, "name": "alice"}"#));
    assert!(dfa.accepts_str(r#"{"name": "bob", "id": 2}"#));
    assert!(dfa.accepts_str(r#"{"active": true, "name": "carol", "id": 3}"#));
    assert!(dfa.accepts_str("{\n  \"id\" : 10 ,\n  \"name\" : \"x\"\n}"));

    // Missing required key.
    assert!(!dfa.accepts_str(r#"{"id": 1}"#));
    assert!(!dfa.accepts_str(r#"{"name": "alice"}"#));
    assert!(!dfa.accepts_str(r#"{}"#));

    // Wrong types.
    assert!(!dfa.accepts_str(r#"{"id": "1", "name": "alice"}"#));
    assert!(!dfa.accepts_str(r#"{"id": 1.5, "name": "alice"}"#));
    assert!(!dfa.accepts_str(r#"{"id": 1, "name": 42}"#));

    // Default additionalProperties: false when properties are specified.
    assert!(!dfa.accepts_str(r#"{"id": 1, "name": "alice", "extra": 1}"#));

    // Duplicate keys and trailing commas rejected.
    assert!(!dfa.accepts_str(r#"{"id": 1, "id": 2, "name": "alice"}"#));
    assert!(!dfa.accepts_str(r#"{"id": 1, "name": "alice",}"#));
}

#[test]
fn test_additional_properties_allowed_and_typed() {
    let schema = r#"{
        "type": "object",
        "properties": {
            "id": {"type": "integer"}
        },
        "required": ["id"],
        "additionalProperties": {"type": "boolean"}
    }"#;
    let dfa = compile_default(schema);
    assert_dfa_invariants(&dfa);

    assert!(dfa.accepts_str(r#"{"id": 1}"#));
    assert!(dfa.accepts_str(r#"{"id": 1, "flag": true, "other": false}"#));
    assert!(dfa.accepts_str(r#"{"flag": true, "id": 1}"#));

    // Known property must still obey its declared schema, not additionalProperties.
    assert!(!dfa.accepts_str(r#"{"id": true}"#));
    // Additional property must obey additionalProperties schema.
    assert!(!dfa.accepts_str(r#"{"id": 1, "flag": 123}"#));
    // Missing required key rejected.
    assert!(!dfa.accepts_str(r#"{"flag": true}"#));
}

#[test]
fn test_enum_const_and_arrays() {
    let schema = r#"{
        "type": "object",
        "properties": {
            "kind": {"const": "point"},
            "status": {"enum": ["ok", "warn", 404, null]},
            "coords": {
                "type": "array",
                "items": {"type": "number"},
                "minItems": 2,
                "maxItems": 3
            },
            "nullable_note": {"type": ["string", "null"]}
        },
        "required": ["kind", "status", "coords"]
    }"#;
    let dfa = compile_default(schema);
    assert_dfa_invariants(&dfa);

    assert!(dfa.accepts_str(r#"{"kind": "point", "status": "ok", "coords": [1, 2]}"#));
    assert!(dfa.accepts_str(
        r#"{"kind": "point", "status": 404, "coords": [1.5, -2.0, 3e1], "nullable_note": null}"#
    ));
    assert!(dfa.accepts_str(
        r#"{"kind": "point", "status": null, "coords": [0, 0], "nullable_note": "hi"}"#
    ));

    // Violations.
    assert!(!dfa.accepts_str(r#"{"kind": "line", "status": "ok", "coords": [1, 2]}"#));
    assert!(!dfa.accepts_str(r#"{"kind": "point", "status": "err", "coords": [1, 2]}"#));
    assert!(!dfa.accepts_str(r#"{"kind": "point", "status": "ok", "coords": [1]}"#));
    assert!(!dfa.accepts_str(r#"{"kind": "point", "status": "ok", "coords": [1, 2, 3, 4]}"#));
    assert!(!dfa
        .accepts_str(r#"{"kind": "point", "status": "ok", "coords": [1, 2], "nullable_note": 5}"#));
}

#[test]
fn test_recursive_ref_with_max_depth() {
    let schema = r##"{
        "$defs": {
            "Node": {
                "type": "object",
                "properties": {
                    "val": {"type": "integer"},
                    "next": {
                        "anyOf": [
                            {"$ref": "#/$defs/Node"},
                            {"type": "null"}
                        ]
                    }
                },
                "required": ["val", "next"]
            }
        },
        "$ref": "#/$defs/Node"
    }"##;

    let opts = CompileOptions {
        max_depth: 2,
        ..CompileOptions::default()
    };
    let dfa = compile_schema_str(schema, &opts).expect("recursive schema should compile");
    assert_dfa_invariants(&dfa);

    // Depth 0 -> null
    assert!(dfa.accepts_str(r#"{"val": 1, "next": null}"#));
    // Depth 0 -> Depth 1 -> Depth 2 -> null (max_depth = 2: val at depth 2 is leaf)
    assert!(dfa.accepts_str(r#"{"val": 1, "next": {"val": 2, "next": null}}"#));
    // Depth 3 exceeds max_depth = 2, so rejected cleanly!
    assert!(!dfa.accepts_str(r#"{"val": 1, "next": {"val": 2, "next": {"val": 3, "next": null}}}"#));
}

#[test]
fn test_large_object_canonical_order_and_unsatisfiable_errors() {
    // 10 properties -> smoothly uses canonical order without 2^10 blowup.
    let schema = r#"{
        "type": "object",
        "properties": {
            "p1": {"type": "integer"},
            "p2": {"type": "string"},
            "p3": {"type": "boolean"},
            "p4": {"type": "number"},
            "p5": {"type": "null"},
            "p6": {"type": "integer"},
            "p7": {"type": "string"},
            "p8": {"type": "boolean"},
            "p9": {"type": "number"},
            "p10": {"type": "integer"}
        },
        "required": ["p1", "p10"]
    }"#;
    let dfa = compile_default(schema);
    assert_dfa_invariants(&dfa);
    assert!(dfa.accepts_str(r#"{"p1": 1, "p3": true, "p10": 10}"#));
    assert!(!dfa.accepts_str(r#"{"p1": 1}"#));

    // Unsatisfiable: required key not in properties with additionalProperties: false.
    let bad_req = r#"{
        "type": "object",
        "properties": {"a": {"type": "integer"}},
        "required": ["a", "missing"]
    }"#;
    let err = compile_schema_str(bad_req, &CompileOptions::default()).unwrap_err();
    assert!(matches!(err, SchemaError::Unsatisfiable(_)));
}

#[test]
fn test_any_schema_and_const_containers() {
    let dfa_any = compile_schema_str(
        r#"{}"#,
        &CompileOptions {
            max_depth: 4,
            ..CompileOptions::default()
        },
    )
    .expect("empty schema should compile");
    assert_dfa_invariants(&dfa_any);
    assert!(dfa_any.accepts_str(r#"{"a": [1, true, null, "hi"], "b": {"c": -3.5}}"#));
    assert!(!dfa_any.accepts_str(r#"{"a": [[[[[1]]]]]}"#)); // depth 5 > max_depth 4

    let dfa_const = compile_default(r#"{"const": {"x": 1, "y": [true, "ok"]}}"#);
    assert_dfa_invariants(&dfa_const);
    assert!(dfa_const.accepts_str(r#"{"x": 1, "y": [true, "ok"]}"#));
    assert!(dfa_const.accepts_str(r#"{"y": [ true , "ok" ], "x": 1}"#));
    assert!(!dfa_const.accepts_str(r#"{"x": 2, "y": [true, "ok"]}"#));

    let dfa_prefix = compile_default(
        r#"{
            "type": "array",
            "prefixItems": [{"type": "integer"}, {"type": "boolean"}],
            "items": {"type": "string"},
            "minItems": 2,
            "maxItems": 3
        }"#,
    );
    assert_dfa_invariants(&dfa_prefix);
    assert!(dfa_prefix.accepts_str(r#"[1, true]"#));
    assert!(dfa_prefix.accepts_str(r#"[1, false, "tail"]"#));
    assert!(!dfa_prefix.accepts_str(r#"[1]"#));
    assert!(!dfa_prefix.accepts_str(r#"[1, "wrong"]"#));
    assert!(!dfa_prefix.accepts_str(r#"[1, true, "a", "b"]"#));
}

#[test]
fn test_non_container_ref_cycles_guarded() {
    // Direct self-cycle without container boundary.
    let direct_cycle = r##"{
        "$defs": {"A": {"$ref": "#/$defs/A"}},
        "$ref": "#/$defs/A"
    }"##;
    let err = compile_schema_str(direct_cycle, &CompileOptions::default()).unwrap_err();
    assert!(matches!(err, SchemaError::InvalidSchema(_)), "got {err:?}");

    // Mutual cycle A -> B -> A.
    let mutual_cycle = r##"{
        "$defs": {
            "A": {"$ref": "#/$defs/B"},
            "B": {"$ref": "#/$defs/A"}
        },
        "$ref": "#/$defs/A"
    }"##;
    let err = compile_schema_str(mutual_cycle, &CompileOptions::default()).unwrap_err();
    assert!(matches!(err, SchemaError::InvalidSchema(_)), "got {err:?}");

    // Cycle through anyOf at the same depth.
    let anyof_cycle = r##"{
        "$defs": {
            "A": {
                "anyOf": [
                    {"$ref": "#/$defs/A"},
                    {"type": "string"}
                ]
            }
        },
        "$ref": "#/$defs/A"
    }"##;
    let err = compile_schema_str(anyof_cycle, &CompileOptions::default()).unwrap_err();
    assert!(matches!(err, SchemaError::InvalidSchema(_)), "got {err:?}");

    // Non-cyclic repeated sibling $ref MUST still work!
    let sibling_refs = r##"{
        "$defs": {"Id": {"type": "integer"}},
        "type": "object",
        "properties": {
            "a": {"$ref": "#/$defs/Id"},
            "b": {"$ref": "#/$defs/Id"}
        },
        "required": ["a", "b"]
    }"##;
    let dfa = compile_default(sibling_refs);
    assert_dfa_invariants(&dfa);
    assert!(dfa.accepts_str(r#"{"a": 1, "b": 2}"#));
}

#[test]
fn test_regex_pattern_and_formats() {
    // Regex patterns: anchored, unanchored, escapes, \d/\w, bounded repeat, length intersection.
    let schema = r#"{
        "type": "object",
        "properties": {
            "code": {"type": "string", "pattern": "^[A-Z]{2}-\\d{3,4}$"},
            "tag": {"type": "string", "pattern": "alpha", "minLength": 5, "maxLength": 10},
            "escaped": {"type": "string", "pattern": "^a\"b\\\\c\\nd$"},
            "uuid": {"type": "string", "format": "uuid"},
            "date": {"type": "string", "format": "date"},
            "dt": {"type": "string", "format": "date-time"},
            "email": {"type": "string", "format": "email"},
            "ip": {"type": "string", "format": "ipv4"}
        },
        "required": ["code", "tag", "escaped", "uuid", "date", "dt", "email", "ip"]
    }"#;
    let dfa = compile_default(schema);
    assert_dfa_invariants(&dfa);

    assert!(dfa.accepts_str(
        r#"{
            "code": "US-042",
            "tag": "xxalphayy",
            "escaped": "a\"b\\c\nd",
            "uuid": "550e8400-e29b-41d4-a716-446655440000",
            "date": "2024-02-29",
            "dt": "2026-11-29T14:30:00Z",
            "email": "alice.smith+dev@sub.example.com",
            "ip": "192.168.0.255"
        }"#
    ));

    // Date edge cases (leap year vs non-leap year, month lengths, year 0000).
    let dfa_date = compile_default(r#"{"type": "string", "format": "date"}"#);
    assert!(dfa_date.accepts_str(r#""2000-02-29""#));
    assert!(dfa_date.accepts_str(r#""2024-02-29""#));
    assert!(dfa_date.accepts_str(r#""2025-12-31""#));
    assert!(!dfa_date.accepts_str(r#""2025-02-29""#));
    assert!(!dfa_date.accepts_str(r#""1900-02-29""#));
    assert!(!dfa_date.accepts_str(r#""2025-04-31""#));
    assert!(!dfa_date.accepts_str(r#""2025-13-01""#));
    assert!(!dfa_date.accepts_str(r#""0000-01-01""#));

    // Date-time offsets & fractional seconds.
    let dfa_dt = compile_default(r#"{"type": "string", "format": "date-time"}"#);
    assert!(dfa_dt.accepts_str(r#""2026-06-15t23:59:59.123+02:00""#));
    assert!(!dfa_dt.accepts_str(r#""2026-06-15T24:00:00Z""#));
    assert!(!dfa_dt.accepts_str(r#""2026-06-15T12:60:00Z""#));

    // IPv4 bounds and leading zeros.
    let dfa_ip = compile_default(r#"{"type": "string", "format": "ipv4"}"#);
    assert!(dfa_ip.accepts_str(r#""0.0.0.0""#));
    assert!(dfa_ip.accepts_str(r#""255.255.255.255""#));
    assert!(!dfa_ip.accepts_str(r#""256.0.0.1""#));
    assert!(!dfa_ip.accepts_str(r#""01.2.3.4""#));
    assert!(!dfa_ip.accepts_str(r#""1.2.3""#));

    // Email & UUID validation.
    let dfa_email = compile_default(r#"{"type": "string", "format": "email"}"#);
    assert!(dfa_email.accepts_str(r#""a@x.co""#));
    assert!(!dfa_email.accepts_str(r#""@x.co""#));
    assert!(!dfa_email.accepts_str(r#""a..b@x.co""#));
    assert!(!dfa_email.accepts_str(r#""a@localhost""#));

    let dfa_uuid = compile_default(r#"{"type": "string", "format": "uuid"}"#);
    assert!(dfa_uuid.accepts_str(r#""123e4567-e89b-12d3-a456-426614174000""#));
    assert!(!dfa_uuid.accepts_str(r#""123e4567-e89b-12d3-a456-42661417400""#));
    assert!(!dfa_uuid.accepts_str(r#""123e4567-e89b-12d3-a456-42661417400g""#));

    // Invalid regex returns SchemaError::InvalidSchema.
    let bad_re = compile_schema_str(
        r#"{"type": "string", "pattern": "[unclosed"}"#,
        &CompileOptions::default(),
    )
    .unwrap_err();
    assert!(matches!(bad_re, SchemaError::InvalidSchema(_)));
}

#[test]
fn test_allof_ref_siblings_and_min_max_properties() {
    // Pydantic v2 style allOf + $ref + title/default + $ref sibling keywords.
    let schema = r##"{
        "$defs": {
            "Address": {
                "type": "object",
                "title": "Address",
                "properties": {
                    "city": {"type": "string", "minLength": 2},
                    "zip": {"type": "string"}
                },
                "required": ["city"]
            },
            "IdStr": {
                "type": "string",
                "pattern": "^[a-z0-9_]+$"
            }
        },
        "type": "object",
        "properties": {
            "id": {
                "$ref": "#/$defs/IdStr",
                "minLength": 4,
                "maxLength": 8,
                "description": "User identifier"
            },
            "home": {
                "allOf": [{"$ref": "#/$defs/Address"}],
                "default": {"city": "NYC"},
                "description": "Primary address"
            },
            "work": {
                "$ref": "#/$defs/Address",
                "required": ["zip"]
            }
        },
        "required": ["id", "home", "work"]
    }"##;
    let dfa = compile_default(schema);
    assert_dfa_invariants(&dfa);

    assert!(dfa.accepts_str(
        r#"{"id": "u_01", "home": {"city": "LA"}, "work": {"city": "SF", "zip": "94107"}}"#
    ));
    // `id` violates $ref sibling minLength: 4
    assert!(!dfa.accepts_str(
        r#"{"id": "u_1", "home": {"city": "LA"}, "work": {"city": "SF", "zip": "94107"}}"#
    ));
    // `work` violates $ref sibling required: ["zip"]
    assert!(!dfa.accepts_str(r#"{"id": "u_01", "home": {"city": "LA"}, "work": {"city": "SF"}}"#));

    // Multi-branch allOf inheritance.
    let allof_inherit = r#"{
        "allOf": [
            {
                "type": "object",
                "properties": {"a": {"type": "integer"}},
                "required": ["a"]
            },
            {
                "type": "object",
                "properties": {"b": {"type": "boolean"}},
                "required": ["b"]
            }
        ]
    }"#;
    let dfa_inherit = compile_default(allof_inherit);
    assert_dfa_invariants(&dfa_inherit);
    assert!(dfa_inherit.accepts_str(r#"{"a": 1, "b": true}"#));
    assert!(!dfa_inherit.accepts_str(r#"{"a": 1}"#));
    assert!(!dfa_inherit.accepts_str(r#"{"a": 1, "b": true, "c": 3}"#));

    // minProperties / maxProperties across unordered, additionalProperties, and ordered objects.
    let bounded_obj = r#"{
        "type": "object",
        "properties": {
            "a": {"type": "integer"},
            "b": {"type": "integer"},
            "c": {"type": "integer"}
        },
        "minProperties": 1,
        "maxProperties": 2
    }"#;
    let dfa_bounded = compile_default(bounded_obj);
    assert_dfa_invariants(&dfa_bounded);
    assert!(!dfa_bounded.accepts_str(r#"{}"#));
    assert!(dfa_bounded.accepts_str(r#"{"a": 1}"#));
    assert!(dfa_bounded.accepts_str(r#"{"c": 3, "a": 1}"#));
    assert!(!dfa_bounded.accepts_str(r#"{"a": 1, "b": 2, "c": 3}"#));

    // minProperties / maxProperties with additionalProperties only.
    let map_obj = r#"{
        "type": "object",
        "additionalProperties": {"type": "boolean"},
        "minProperties": 1,
        "maxProperties": 2
    }"#;
    let dfa_map = compile_default(map_obj);
    assert_dfa_invariants(&dfa_map);
    assert!(!dfa_map.accepts_str(r#"{}"#));
    assert!(dfa_map.accepts_str(r#"{"k1": true}"#));
    assert!(dfa_map.accepts_str(r#"{"k1": true, "k2": false}"#));
    assert!(!dfa_map.accepts_str(r#"{"k1": true, "k2": false, "k3": true}"#));

    // Ordered large object (>5 props) with minProperties / maxProperties.
    let large_bounded = r#"{
        "type": "object",
        "properties": {
            "p1": {"type": "integer"},
            "p2": {"type": "integer"},
            "p3": {"type": "integer"},
            "p4": {"type": "integer"},
            "p5": {"type": "integer"},
            "p6": {"type": "integer"}
        },
        "minProperties": 2,
        "maxProperties": 3
    }"#;
    let dfa_large = compile_default(large_bounded);
    assert_dfa_invariants(&dfa_large);
    assert!(!dfa_large.accepts_str(r#"{"p1": 1}"#));
    assert!(dfa_large.accepts_str(r#"{"p1": 1, "p4": 4}"#));
    assert!(dfa_large.accepts_str(r#"{"p2": 2, "p3": 3, "p6": 6}"#));
    assert!(!dfa_large.accepts_str(r#"{"p1": 1, "p2": 2, "p3": 3, "p4": 4}"#));
}
