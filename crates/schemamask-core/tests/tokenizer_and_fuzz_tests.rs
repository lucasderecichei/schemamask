use std::sync::Arc;

use schemamask_core::{
    compile_schema, compile_schema_str, decode_gpt2_byte_level, CompileOptions, CompiledGrammar,
    LogitsConstraint, MatchError, SchemaMatcher, TokenizerIndex,
};
use serde_json::{json, Value};

/// Deterministic 64-bit PRNG for reproducible property-based fuzz testing.
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn gen_range(&mut self, upper: usize) -> usize {
        (self.next_u64() % (upper as u64)) as usize
    }
}

/// Encodes raw bytes into GPT-2 byte-level unicode string (`bytes_to_unicode`).
fn encode_gpt2_byte_level(bytes: &[u8]) -> String {
    let mut table = ['\0'; 256];
    let mut n = 0u32;
    for b in 0..=255u32 {
        let keep =
            (0x21..=0x7E).contains(&b) || (0xA1..=0xAC).contains(&b) || (0xAE..=0xFF).contains(&b);
        if keep {
            table[b as usize] = char::from_u32(b).unwrap();
        } else {
            table[b as usize] = char::from_u32(256 + n).unwrap();
            n += 1;
        }
    }
    bytes.iter().map(|&b| table[b as usize]).collect()
}

/// Builds a realistic synthetic GPT-2/Qwen-style BPE `tokenizer.json` with:
/// - All 256 single-byte tokens
/// - Multi-byte JSON boundary tokens (`": "`, `"},\n  "`, `"true,"`, etc.)
/// - Split multi-byte UTF-8 fragments (`F0 9F` + `98 80`, `E6 97` + `A5`)
/// - Special tokens including EOS
fn build_bpe_tokenizer_json() -> (String, u32) {
    let mut vocab_map = serde_json::Map::new();
    let mut next_id = 0u32;

    // 1. All 256 single-byte tokens.
    for b in 0..=255u8 {
        let s = encode_gpt2_byte_level(&[b]);
        vocab_map.insert(s, json!(next_id));
        next_id += 1;
    }

    // 2. Multi-character BPE tokens including boundary-crossing JSON tokens & UTF-8 fragments.
    let multi_tokens: &[&[u8]] = &[
        b"\": \"",
        b"\": ",
        b"\"},\n  \"",
        b"},\n  \"",
        b"\n  \"",
        b"  ",
        b"   ",
        b"\n\n",
        b"true,",
        b"false,",
        b"null,",
        b"true",
        b"false",
        b"null",
        b"{\"",
        b"\"}",
        b"\"],",
        b"[\"",
        b"\": [",
        b"\": {",
        b"\", \"",
        b"\",",
        b"}, ",
        b": ",
        b", ",
        b"00",
        b"12",
        b"42",
        b"100",
        b"-1",
        b"0.5",
        b"3.14",
        b"1e5",
        b"hello",
        b"world",
        b"alpha",
        b"beta",
        b"gamma",
        b"id",
        b"ok",
        b"name",
        b"status",
        b"items",
        b"active",
        b"val",
        b"next",
        b"\\n",
        b"\\\"",
        b"\\u0041",
        b"\\uD83D\\uDE00",
        // Partial UTF-8 tokens for `😀` (F0 9F 98 80) and `日` (E6 97 A5)
        &[b'"', 0xF0, 0x9F],
        &[0x98, 0x80, b'"'],
        &[0xE6, 0x97],
        &[0xA5],
    ];

    for &tok in multi_tokens {
        let s = encode_gpt2_byte_level(tok);
        vocab_map.entry(s).or_insert_with(|| {
            let id = next_id;
            next_id += 1;
            json!(id)
        });
    }

    let bos_id = next_id;
    let eos_id = next_id + 1;
    let pad_id = next_id + 2;

    let tokenizer_json = json!({
        "version": "1.0",
        "added_tokens": [
            {"id": bos_id, "content": "<|im_start|>", "special": true},
            {"id": eos_id, "content": "<|im_end|>", "special": true},
            {"id": pad_id, "content": "<|pad|>", "special": true}
        ],
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false},
        "decoder": {"type": "ByteLevel", "add_prefix_space": false},
        "model": {
            "type": "BPE",
            "vocab": vocab_map,
            "merges": []
        }
    });

    (tokenizer_json.to_string(), eos_id)
}

#[test]
fn test_gpt2_byte_level_decoding_and_special_tokens() {
    assert_eq!(decode_gpt2_byte_level("ĠhelloĊ"), b" hello\n");
    assert_eq!(decode_gpt2_byte_level("Ġ\":Ġ"), b" \": ");

    let (json_str, eos_id) = build_bpe_tokenizer_json();
    let tok = TokenizerIndex::from_json_str(&json_str, None).expect("tokenizer should parse");
    assert_eq!(tok.primary_eos_token_id(), Some(eos_id));
    assert!(tok.is_special(eos_id));
    assert!(tok.is_special(eos_id - 1)); // <|im_start|>
    assert!(tok.is_special(eos_id + 1)); // <|pad|>
    assert!(!tok.is_special(0));
}

#[test]
fn test_sentencepiece_byte_fallback_and_metaspace() {
    let sp_json = json!({
        "version": "1.0",
        "added_tokens": [
            {"id": 0, "content": "<unk>", "special": true},
            {"id": 1, "content": "<s>", "special": true},
            {"id": 2, "content": "</s>", "special": true}
        ],
        "decoder": {
            "type": "Sequence",
            "decoders": [
                {"type": "ByteFallback"},
                {"type": "Metaspace"}
            ]
        },
        "model": {
            "type": "BPE",
            "byte_fallback": true,
            "vocab": {
                "<unk>": 0,
                "<s>": 1,
                "</s>": 2,
                "<0x0A>": 3,
                "<0xF0>": 4,
                "\u{2581}true": 5,
                "\"": 6
            },
            "merges": []
        }
    });
    let tok = TokenizerIndex::from_json_str(&sp_json.to_string(), None).unwrap();
    assert_eq!(tok.primary_eos_token_id(), Some(2));
    assert_eq!(tok.token_bytes(3), Some(&[0x0A][..]));
    assert_eq!(tok.token_bytes(4), Some(&[0xF0][..]));
    assert_eq!(tok.token_bytes(5), Some(b" true".as_slice()));
}

#[test]
fn test_bitmask_matches_bruteforce_and_boundary_tokens() {
    let (json_str, eos_id) = build_bpe_tokenizer_json();
    let tok = Arc::new(TokenizerIndex::from_json_str(&json_str, None).unwrap());

    let schema = r#"{
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "ok": {"type": "boolean"}
        },
        "required": ["name", "ok"]
    }"#;
    let dfa = compile_schema_str(schema, &CompileOptions::default()).unwrap();
    let grammar = Arc::new(CompiledGrammar::new(dfa, Arc::clone(&tok)));

    // Verify lazy and eager bitmasks agree with brute-force `advance_token` on every token.
    let mut matcher = grammar.matcher();
    let mut mask_buf = vec![0u64; grammar.bitmask_len()];

    // Check initial state + several intermediate states across multi-byte boundary tokens.
    let mut step_tokens = Vec::new();
    for (idx, bytes) in (0..tok.vocab_size() as u32).filter_map(|id| {
        if tok.is_special(id) {
            None
        } else {
            tok.token_bytes(id).map(|b| (id, b))
        }
    }) {
        if bytes == b"{\"" {
            step_tokens.push(idx);
            break;
        }
    }
    assert_eq!(step_tokens.len(), 1);

    // Helper closure to verify bitmask == brute force.
    let verify_current_mask = |m: &SchemaMatcher, buf: &mut [u64]| {
        m.fill_bitmask(buf);
        let mut logits = vec![1.0f32; tok.vocab_size() + 13];
        m.apply_logits_mask(&mut logits);

        for tid in 0..tok.vocab_size() as u32 {
            let bit_set = (buf[(tid >> 6) as usize] & (1u64 << (tid & 63))) != 0;
            let mut probe = SchemaMatcher::new(Arc::clone(&grammar));
            // Advance probe to same state via current_state check? Easier: clone via state test.
            let mut brute_ok = true;
            if tid == eos_id {
                brute_ok = m.is_complete();
            } else if tok.is_special(tid) {
                brute_ok = false;
            } else {
                let mut s = m.current_state();
                for &b in tok.token_bytes(tid).unwrap() {
                    s = grammar.dfa().step(s, b);
                    if s == schemamask_core::DEAD_STATE {
                        brute_ok = false;
                        break;
                    }
                }
            }
            let _ = &mut probe;
            assert_eq!(
                bit_set,
                brute_ok,
                "bitmask mismatch for token {tid} ({:?}) at state {}",
                tok.token_bytes(tid),
                m.current_state()
            );
            if bit_set {
                assert_eq!(logits[tid as usize], 1.0);
            } else {
                assert_eq!(logits[tid as usize], f32::NEG_INFINITY);
            }
        }
        // Check padded tail beyond vocab_size is masked to -inf.
        for &v in &logits[tok.vocab_size()..] {
            assert_eq!(v, f32::NEG_INFINITY);
        }
    };

    verify_current_mask(&matcher, &mut mask_buf);
    // EOS must be disallowed before JSON is complete.
    assert!(matches!(
        matcher.advance_token(eos_id),
        Err(MatchError::InvalidToken { .. })
    ));

    // Advance with `{"`, `"name"`, `": "`, partial UTF-8 `[b'"', 0xF0, 0x9F]`, `[0x98, 0x80, b'"']`, `", "`, `"ok"`, `": "`, `"true"`, `"}"`, EOS.
    let find_tok = |target: &[u8]| -> u32 {
        (0..tok.vocab_size() as u32)
            .find(|&id| !tok.is_special(id) && tok.token_bytes(id) == Some(target))
            .unwrap_or_else(|| panic!("missing token {:?}", target))
    };

    let sequence = [
        find_tok(b"{\""),
        find_tok(b"name"),
        find_tok(b"\": "),
        find_tok(&[b'"', 0xF0, 0x9F]),
        find_tok(&[0x98, 0x80, b'"']),
        find_tok(b", "),
        find_tok(b"\""),
        find_tok(b"ok"),
        find_tok(b"\": "),
        find_tok(b"true"),
        find_tok(b"}"),
    ];
    for tid in sequence {
        matcher.advance_token(tid).unwrap();
        verify_current_mask(&matcher, &mut mask_buf);
    }
    assert!(matcher.is_complete());
    matcher.advance_token(eos_id).unwrap();
    assert!(matcher.is_finished());

    // Eager precompute check.
    grammar.precompute_all();
    assert_eq!(
        grammar.cached_states_count(),
        grammar.dfa().num_states() as usize
    );

    // Reset check.
    matcher.reset();
    assert!(!matcher.is_complete());
    assert!(!matcher.is_finished());
    assert_eq!(matcher.current_state(), 0);
}

/// Minimal recursive JSON Schema validator over `serde_json::Value` for property-based fuzz assertions.
fn validate_json_schema(val: &Value, schema: &Value, root: &Value) -> bool {
    match schema {
        Value::Bool(b) => return *b,
        Value::Object(_) => {}
        _ => return false,
    }
    let obj = schema.as_object().unwrap();

    if let Some(ref_str) = obj.get("$ref").and_then(Value::as_str) {
        let target = resolve_ptr(root, ref_str);
        return validate_json_schema(val, target, root);
    }
    if let Some(c) = obj.get("const") {
        if val != c {
            return false;
        }
    }
    if let Some(Value::Array(arr)) = obj.get("enum") {
        if !arr.iter().any(|e| e == val) {
            return false;
        }
    }
    if let Some(Value::Array(branches)) = obj.get("anyOf") {
        if !branches.iter().any(|b| validate_json_schema(val, b, root)) {
            return false;
        }
    }
    if let Some(Value::Array(branches)) = obj.get("oneOf") {
        let matches = branches
            .iter()
            .filter(|b| validate_json_schema(val, b, root))
            .count();
        if matches == 0 {
            return false;
        }
    }

    if let Some(ty) = obj.get("type") {
        let ok = match ty {
            Value::String(s) => matches_type(val, s),
            Value::Array(arr) => arr
                .iter()
                .filter_map(Value::as_str)
                .any(|s| matches_type(val, s)),
            _ => false,
        };
        if !ok {
            return false;
        }
    }

    if let Some(arr) = val.as_array() {
        if let Some(min) = obj.get("minItems").and_then(Value::as_u64) {
            if (arr.len() as u64) < min {
                return false;
            }
        }
        if let Some(max) = obj.get("maxItems").and_then(Value::as_u64) {
            if (arr.len() as u64) > max {
                return false;
            }
        }
        let prefix_len = obj
            .get("prefixItems")
            .and_then(Value::as_array)
            .map_or(0, |p| p.len());
        if let Some(Value::Array(prefix)) = obj.get("prefixItems") {
            for (item, p_schema) in arr.iter().zip(prefix.iter()) {
                if !validate_json_schema(item, p_schema, root) {
                    return false;
                }
            }
        }
        if let Some(items_schema) = obj.get("items") {
            for item in arr.iter().skip(prefix_len) {
                if !validate_json_schema(item, items_schema, root) {
                    return false;
                }
            }
        }
    }

    if let Some(map) = val.as_object() {
        if let Some(Value::Array(req)) = obj.get("required") {
            for r in req {
                let k = r.as_str().unwrap();
                if !map.contains_key(k) {
                    return false;
                }
            }
        }
        let props = obj.get("properties").and_then(Value::as_object);
        let add_default = if props.is_some() {
            Value::Bool(false)
        } else {
            Value::Bool(true)
        };
        let add_schema = obj.get("additionalProperties").unwrap_or(&add_default);
        for (k, v) in map {
            if let Some(p_map) = props {
                if let Some(p_schema) = p_map.get(k) {
                    if !validate_json_schema(v, p_schema, root) {
                        return false;
                    }
                    continue;
                }
            }
            if !validate_json_schema(v, add_schema, root) {
                return false;
            }
        }
    }

    if let Some(s) = val.as_str() {
        let len = s.chars().count() as u64;
        if let Some(min) = obj.get("minLength").and_then(Value::as_u64) {
            if len < min {
                return false;
            }
        }
        if let Some(max) = obj.get("maxLength").and_then(Value::as_u64) {
            if len > max {
                return false;
            }
        }
    }

    true
}

fn matches_type(val: &Value, ty: &str) -> bool {
    match ty {
        "null" => val.is_null(),
        "boolean" => val.is_boolean(),
        "integer" => {
            val.is_i64()
                || val.is_u64()
                // `serde_json` parses JSON `-0` as `f64(-0.0)`, which is a valid JSON Schema integer.
                || val.as_f64().is_some_and(|f| f.is_finite() && f.fract() == 0.0)
        }
        "number" => val.is_number(),
        "string" => val.is_string(),
        "array" => val.is_array(),
        "object" => val.is_object(),
        _ => false,
    }
}

fn resolve_ptr<'a>(root: &'a Value, ptr: &str) -> &'a Value {
    if ptr == "#" {
        return root;
    }
    let mut cur = root;
    for seg in ptr.strip_prefix("#/").unwrap().split('/') {
        cur = &cur[seg];
    }
    cur
}

#[test]
fn test_property_fuzz_10_schemas_500_trajectories() {
    let (json_str, eos_id) = build_bpe_tokenizer_json();
    let tokenizer = Arc::new(TokenizerIndex::from_json_str(&json_str, None).unwrap());

    let schemas: Vec<Value> = vec![
        // 1. Flat user record with required + optional + enum
        json!({
            "type": "object",
            "properties": {
                "id": {"type": "integer"},
                "role": {"enum": ["admin", "user", "guest"]},
                "active": {"type": "boolean"}
            },
            "required": ["id", "role"]
        }),
        // 2. Nested address + tags array (bounded)
        json!({
            "type": "object",
            "properties": {
                "name": {"type": "string", "maxLength": 12},
                "address": {
                    "type": "object",
                    "properties": {
                        "zip": {"type": "integer"},
                        "city": {"type": "string", "maxLength": 10}
                    },
                    "required": ["zip", "city"]
                },
                "tags": {
                    "type": "array",
                    "items": {"type": "string", "maxLength": 8},
                    "minItems": 1,
                    "maxItems": 3
                }
            },
            "required": ["name", "address", "tags"]
        }),
        // 3. Tool-call schema with union types & const
        json!({
            "type": "object",
            "properties": {
                "tool": {"const": "search_docs"},
                "args": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "maxLength": 16},
                        "limit": {"type": ["integer", "null"]},
                        "filters": {
                            "type": "array",
                            "items": {"enum": ["pdf", "md", "txt"]},
                            "maxItems": 4
                        }
                    },
                    "required": ["query"]
                }
            },
            "required": ["tool", "args"]
        }),
        // 4. Tuple prefixItems + number
        json!({
            "type": "object",
            "properties": {
                "point": {
                    "type": "array",
                    "prefixItems": [
                        {"type": "number"},
                        {"type": "number"},
                        {"type": "string", "maxLength": 6}
                    ],
                    "items": {"type": "boolean"},
                    "minItems": 2,
                    "maxItems": 4
                }
            },
            "required": ["point"]
        }),
        // 5. Recursive linked list via $defs/$ref bounded to depth 3
        json!({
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
        }),
        // 6. Discriminated union via anyOf
        json!({
            "anyOf": [
                {
                    "type": "object",
                    "properties": {
                        "kind": {"const": "ok"},
                        "value": {"type": "number"}
                    },
                    "required": ["kind", "value"]
                },
                {
                    "type": "object",
                    "properties": {
                        "kind": {"const": "err"},
                        "code": {"type": "integer"},
                        "msg": {"type": "string", "maxLength": 10}
                    },
                    "required": ["kind", "code"]
                }
            ]
        }),
        // 7. Object with properties + additionalProperties typed schema
        json!({
            "type": "object",
            "properties": {
                "version": {"const": 1}
            },
            "additionalProperties": {"type": "boolean"}
        }),
        // 8. Large 8-property object (canonical order path)
        json!({
            "type": "object",
            "properties": {
                "f1": {"type": "integer"},
                "f2": {"type": "boolean"},
                "f3": {"type": "null"},
                "f4": {"enum": ["a", "b"]},
                "f5": {"type": "number"},
                "f6": {"type": "string", "maxLength": 6},
                "f7": {"type": "integer"},
                "f8": {"type": "boolean"}
            },
            "required": ["f1", "f4", "f8"]
        }),
        // 9. Nested 2D matrix of integers
        json!({
            "type": "array",
            "items": {
                "type": "array",
                "items": {"type": "integer"},
                "minItems": 1,
                "maxItems": 2
            },
            "minItems": 1,
            "maxItems": 3
        }),
        // 10. Mixed const containers + nullable fields
        json!({
            "type": "object",
            "properties": {
                "meta": {"const": {"v": 2, "flags": [true, false]}},
                "note": {"type": ["string", "null"], "maxLength": 8}
            },
            "required": ["meta", "note"]
        }),
    ];

    let mut rng = Rng(0xDEAD_BEEF_CAFE_BABEu64);
    let options = CompileOptions {
        max_depth: 3,
        ..CompileOptions::default()
    };

    for (s_idx, schema) in schemas.iter().enumerate() {
        let dfa = compile_schema(schema, &options)
            .unwrap_or_else(|e| panic!("schema {s_idx} failed to compile: {e}"));
        let grammar = Arc::new(CompiledGrammar::new(dfa, Arc::clone(&tokenizer)));
        let mut matcher = grammar.matcher();
        let mut bitmask = vec![0u64; grammar.bitmask_len()];
        let mut allowed: Vec<u32> = Vec::with_capacity(tokenizer.vocab_size());

        for traj in 0..500 {
            matcher.reset();
            let mut emitted = Vec::new();
            let mut steps = 0usize;

            loop {
                matcher.fill_bitmask(&mut bitmask);
                allowed.clear();
                for (w_idx, &word) in bitmask.iter().enumerate() {
                    let mut w = word;
                    while w != 0 {
                        let bit = w.trailing_zeros() as usize;
                        let tid = (w_idx * 64 + bit) as u32;
                        if (tid as usize) < tokenizer.vocab_size() {
                            allowed.push(tid);
                        }
                        w &= w - 1;
                    }
                }

                assert!(
                    !allowed.is_empty(),
                    "schema {s_idx} trajectory {traj} hit EMPTY allowed bitmask at state {} after {} tokens",
                    matcher.current_state(),
                    emitted.len()
                );

                // Sample uniformly from allowed tokens.
                let choice = if steps > 256 && allowed.contains(&eos_id) {
                    // Guard against improbable pathological whitespace loops by letting EOS terminate if available past 256 steps.
                    eos_id
                } else {
                    allowed[rng.gen_range(allowed.len())]
                };

                matcher
                    .advance_token(choice)
                    .unwrap_or_else(|e| panic!("allowed token {choice} failed advance: {e}"));

                if choice == eos_id {
                    break;
                }
                emitted.push(choice);
                steps += 1;
                assert!(
                    steps < 4096,
                    "schema {s_idx} trajectory {traj} exceeded 4096 tokens without EOS"
                );
            }

            let raw_bytes = tokenizer.decode_bytes(&emitted);
            let text = std::str::from_utf8(&raw_bytes).unwrap_or_else(|e| {
                panic!("schema {s_idx} traj {traj} produced invalid UTF-8: {e}")
            });
            let parsed: Value = serde_json::from_str(text).unwrap_or_else(|e| {
                panic!("schema {s_idx} traj {traj} failed serde_json::from_str: {e}\ntext={text}")
            });
            assert!(
                validate_json_schema(&parsed, schema, schema),
                "schema {s_idx} traj {traj} failed schema validation!\njson={text}"
            );
        }
    }
}

#[test]
fn test_serialization_and_jump_forward_decoding() {
    let (json_str, eos_id) = build_bpe_tokenizer_json();
    let tok = Arc::new(TokenizerIndex::from_json_str(&json_str, None).unwrap());

    // Round-trip TokenizerIndex binary serialization.
    let tok_bytes = tok.to_bytes();
    let tok_reloaded = Arc::new(TokenizerIndex::from_bytes(&tok_bytes).unwrap());
    assert_eq!(tok.vocab_size(), tok_reloaded.vocab_size());
    assert_eq!(tok.num_trie_nodes(), tok_reloaded.num_trie_nodes());
    assert_eq!(tok.fingerprint(), tok_reloaded.fingerprint());

    let schema = r#"{
        "type": "object",
        "properties": {
            "tool_name": {"enum": ["search_codebase", "run_sql"]},
            "p2": {"type": "integer"},
            "p3": {"type": "boolean"},
            "p4": {"type": "string"},
            "p5": {"type": "null"},
            "p6": {"type": "integer"}
        },
        "required": ["tool_name", "p2"]
    }"#;
    let dfa = compile_schema_str(schema, &CompileOptions::default()).unwrap();
    let grammar = Arc::new(CompiledGrammar::new(dfa, Arc::clone(&tok)));
    grammar.precompute_all();
    let expected_cached = grammar.cached_states_count();
    assert!(expected_cached > 0);

    // Self-contained serialization (including embedded tokenizer + precomputed masks).
    let full_bytes = grammar.to_bytes(true);
    let grammar_full = Arc::new(CompiledGrammar::from_bytes(&full_bytes, None).unwrap());
    assert_eq!(grammar_full.dfa().num_states(), grammar.dfa().num_states());
    assert_eq!(grammar_full.cached_states_count(), expected_cached);

    // Grammar-only serialization with external tokenizer + fingerprint check.
    let slim_bytes = grammar.to_bytes(false);
    assert!(slim_bytes.len() < full_bytes.len());
    let grammar_slim = Arc::new(
        CompiledGrammar::from_bytes(&slim_bytes, Some(Arc::clone(&tok_reloaded))).unwrap(),
    );
    assert_eq!(grammar_slim.cached_states_count(), expected_cached);
    assert!(CompiledGrammar::from_bytes(&slim_bytes, None).is_err());

    // Jump-forward bytes & tokens on ordered schema: jumps straight to `{"tool_name": "`.
    let mut m_bytes = grammar_full.matcher();
    let peeked = m_bytes.peek_jump_forward_bytes(true, 4096);
    assert_eq!(peeked, b"{\"tool_name\": \"");
    let jumped = m_bytes.jump_forward_bytes(true, 4096);
    assert_eq!(jumped, peeked);

    let mut m_tokens = grammar_full.matcher();
    let jumped_tids = m_tokens.jump_forward_tokens(true, 4096);
    assert!(!jumped_tids.is_empty());
    assert_eq!(
        tok_reloaded.decode_bytes(&jumped_tids),
        b"{\"tool_name\": \""
    );
    assert_eq!(m_tokens.current_state(), m_bytes.current_state());

    // Continue decoding from jumped state and validate final JSON.
    let mut m_clone = m_tokens.clone();
    m_clone.advance_bytes(b"run_sql\", \"p2\": 7}").unwrap();
    assert!(m_clone.is_complete());
    m_clone.advance_token(eos_id).unwrap();
    assert!(m_clone.is_finished());

    // Corrupt serialized payloads are rejected cleanly.
    let mut bad = full_bytes.clone();
    bad[0] = b'X';
    assert!(CompiledGrammar::from_bytes(&bad, None).is_err());
}

#[test]
fn test_rust_inference_sampler_helpers() {
    let (json_str, eos_id) = build_bpe_tokenizer_json();
    let tok = Arc::new(TokenizerIndex::from_json_str(&json_str, None).unwrap());
    let dfa = compile_schema_str(r#"{"type":"boolean"}"#, &CompileOptions::default()).unwrap();
    let grammar = Arc::new(CompiledGrammar::new(dfa, Arc::clone(&tok)));
    let mut matcher = grammar.matcher();

    // `LogitsConstraint` trait + `allowed_tokens` + `sample_greedy` + sparse + f64
    let mut allowed = Vec::new();
    matcher.allowed_tokens(&mut allowed);
    assert!(!allowed.is_empty());
    for &tid in &allowed {
        assert!(matcher.is_token_allowed(tid));
    }
    assert!(!matcher.is_token_allowed(eos_id));

    let true_tid = (0..tok.vocab_size() as u32)
        .find(|&id| !tok.is_special(id) && tok.token_bytes(id) == Some(b"true"))
        .unwrap();

    let mut logits_f32 = vec![0.0f32; tok.vocab_size()];
    logits_f32[eos_id as usize] = 100.0; // disallowed should never be picked
    logits_f32[true_tid as usize] = 5.0;
    assert_eq!(matcher.sample_greedy(&logits_f32), Some(true_tid));

    let mut logits_f64 = vec![1.0f64; tok.vocab_size()];
    matcher.apply_logits_mask_f64(&mut logits_f64);
    assert_eq!(logits_f64[true_tid as usize], 1.0);
    assert!(
        logits_f64[eos_id as usize].is_infinite() && logits_f64[eos_id as usize].is_sign_negative()
    );

    let mut sparse_ids = [eos_id, true_tid];
    let mut sparse_logits = [10.0f32, 2.0f32];
    matcher.apply_sparse_logits_mask_f32(&sparse_ids, &mut sparse_logits);
    assert!(sparse_logits[0].is_infinite() && sparse_logits[0].is_sign_negative());
    assert_eq!(sparse_logits[1], 2.0);
    let _ = &mut sparse_ids;

    // `LogitsConstraint::advance` & `mask_logits_f32`
    LogitsConstraint::mask_logits_f32(&matcher, &mut logits_f32);
    assert!(logits_f32[eos_id as usize].is_infinite());
    LogitsConstraint::advance(&mut matcher, true_tid).unwrap();
    assert!(LogitsConstraint::is_complete(&matcher));
    LogitsConstraint::advance(&mut matcher, eos_id).unwrap();
    assert!(LogitsConstraint::is_finished(&matcher));
}
