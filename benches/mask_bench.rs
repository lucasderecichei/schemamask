use std::path::Path;
use std::sync::Arc;

use criterion::{black_box, criterion_group, criterion_main, BatchSize, Criterion};
use schemamask_core::{compile_schema_str, CompileOptions, CompiledGrammar, TokenizerIndex};

const SIMPLE_SCHEMA: &str = r#"{
    "type": "object",
    "properties": {
        "answer": {"enum": ["yes", "no", "unknown"]},
        "confidence": {"type": "number"}
    },
    "required": ["answer", "confidence"]
}"#;

const NESTED_SCHEMA: &str = r#"{
    "type": "object",
    "properties": {
        "user": {
            "type": "object",
            "properties": {
                "id": {"type": "integer"},
                "name": {"type": "string"},
                "roles": {
                    "type": "array",
                    "items": {"enum": ["admin", "editor", "viewer"]},
                    "minItems": 1,
                    "maxItems": 4
                }
            },
            "required": ["id", "name", "roles"]
        },
        "verified": {"type": "boolean"}
    },
    "required": ["user", "verified"]
}"#;

const TOOL_CALL_SCHEMA: &str = r#"{
    "type": "object",
    "properties": {
        "tool_name": {"enum": ["search_codebase", "run_sql", "create_ticket", "send_email"]},
        "request_id": {"type": "string"},
        "dry_run": {"type": "boolean"},
        "priority": {"type": "integer"},
        "timeout_ms": {"type": ["integer", "null"]},
        "arguments": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "filters": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "field": {"type": "string"},
                            "op": {"enum": ["eq", "ne", "gt", "lt", "in"]},
                            "value": {"type": ["string", "number", "boolean", "null"]}
                        },
                        "required": ["field", "op", "value"]
                    },
                    "maxItems": 5
                },
                "limit": {"type": "integer"},
                "offset": {"type": "integer"}
            },
            "required": ["query"]
        },
        "metadata": {
            "type": "object",
            "properties": {
                "trace_id": {"type": "string"},
                "caller": {"type": "string"}
            },
            "required": ["trace_id"]
        }
    },
    "required": ["tool_name", "request_id", "arguments"]
}"#;

fn load_benchmark_tokenizer() -> Arc<TokenizerIndex> {
    let qwen_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(".cache/qwen25/tokenizer.json");
    if qwen_path.exists() {
        return Arc::new(
            TokenizerIndex::from_file(&qwen_path, None)
                .expect("failed to load qwen tokenizer.json"),
        );
    }

    // Fallback synthetic 131,072-token vocab when running offline without `.cache/qwen25/tokenizer.json`.
    let mut tokens = Vec::with_capacity(131_072);
    for b in 0..=255u8 {
        tokens.push(vec![b]);
    }
    for i in 256..131_071usize {
        tokens.push(format!("tok_{i}").into_bytes());
    }
    tokens.push(Vec::new()); // EOS
    let eos = (tokens.len() - 1) as u32;
    Arc::new(TokenizerIndex::from_vocab(tokens, vec![eos], &[]).unwrap())
}

fn bench_dfa_compilation(c: &mut Criterion) {
    let opts = CompileOptions::default();
    let mut group = c.benchmark_group("dfa_compile");
    group.bench_function("simple", |b| {
        b.iter(|| black_box(compile_schema_str(black_box(SIMPLE_SCHEMA), &opts).unwrap()))
    });
    group.bench_function("nested", |b| {
        b.iter(|| black_box(compile_schema_str(black_box(NESTED_SCHEMA), &opts).unwrap()))
    });
    group.bench_function("tool_call", |b| {
        b.iter(|| black_box(compile_schema_str(black_box(TOOL_CALL_SCHEMA), &opts).unwrap()))
    });
    group.finish();
}

fn bench_mask_computation(c: &mut Criterion) {
    let tok = load_benchmark_tokenizer();
    let opts = CompileOptions::default();
    let dfa_nested = compile_schema_str(NESTED_SCHEMA, &opts).unwrap();
    let dfa_tool = compile_schema_str(TOOL_CALL_SCHEMA, &opts).unwrap();

    // Find representative string-body state inside `tool_call`.
    let find_string_state = |dfa: &schemamask_core::Dfa| -> u32 {
        let mut s = dfa.start_state();
        for &b in b"{\"tool_name\": \"run_sql\", \"request_id\": \"" {
            s = dfa.step(s, b);
            assert_ne!(s, schemamask_core::DEAD_STATE);
        }
        s
    };
    let tool_str_state = find_string_state(&dfa_tool);

    let mut group = c.benchmark_group("mask_compute");
    group.bench_function("cold_start_state_nested", |b| {
        b.iter_batched(
            || CompiledGrammar::new(dfa_nested.clone(), Arc::clone(&tok)),
            |g| black_box(g.get_or_compute_mask(0).len()),
            BatchSize::SmallInput,
        )
    });
    group.bench_function("cold_string_state_tool_call", |b| {
        b.iter_batched(
            || CompiledGrammar::new(dfa_tool.clone(), Arc::clone(&tok)),
            |g| black_box(g.get_or_compute_mask(tool_str_state).len()),
            BatchSize::SmallInput,
        )
    });

    let grammar = Arc::new(CompiledGrammar::new(dfa_tool, Arc::clone(&tok)));
    grammar.precompute_all();
    let matcher = grammar.matcher();
    let mut bitmask_out = vec![0u64; grammar.bitmask_len()];
    let mut logits = vec![1.0f32; tok.vocab_size()];

    group.bench_function("cached_fill_bitmask", |b| {
        b.iter(|| {
            matcher.fill_bitmask(black_box(&mut bitmask_out));
        })
    });
    group.bench_function("cached_apply_logits_mask", |b| {
        b.iter(|| {
            logits.fill(1.0);
            matcher.apply_logits_mask(black_box(&mut logits));
        })
    });
    group.finish();
}

criterion_group!(benches, bench_dfa_compilation, bench_mask_computation);
criterion_main!(benches);
