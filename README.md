# schemamask

High-performance, CPU-bound grammar-constrained decoding engine in Rust with zero-copy PyO3 Python bindings and a drop-in Hugging Face `LogitsProcessor`.

`schemamask` compiles JSON Schemas at compile time into minimised byte-level Deterministic Finite Automata (DFAs), pairs them with a compressed byte-level BPE vocabulary prefix trie, and produces packed `u64` bitmasks and in-place `-inf` logit masks with **zero runtime regex** and **zero heap allocations on the decoding hot path**.

---

## Architecture

```
  JSON Schema ──▶ Schema IR (depth-bounded, $ref-resolved)
                        │
                        ▼
                 Byte-level NFA (0..=255 bytes, strict RFC 8259 + UTF-8)
                        │
                        ▼  Subset construction (minterm byte splitting)
                        │  + Co-reachable pruning (zero dead states)
                        │  + Hopcroft minimisation
                        ▼
               Minimised Flat DFA (O(1) 256-entry transition rows)
                        │
   HF tokenizer.json ───┤
   (GPT-2 / Llama-3 /   ▼
    Qwen2.5 BPE)   Compressed Radix Prefix Trie (169k nodes for 151k vocab)
                        │  + 64-bit subtree self-loop summary pruning
                        ▼
                CompiledGrammar ──▶ OnceLock<Box<[u64]>> per-state cache
                        │
                        ▼  SchemaMatcher (zero-alloc hot path)
              ┌─────────┴──────────┐
              ▼                    ▼
     fill_bitmask(&mut [u64])   apply_logits_mask(&mut [f32])
     (NumPy / GPU uint8 LUT)    (in-place PyBuffer / CPU Tensor)
```

### Key Design Choices
- **Strict RFC 8259 & UTF-8 Byte Automaton**: Enforces valid JSON numbers (no leading zeros; exponents default to `<= 308` for IEEE-754 `f64` parser safety, with opt-in `allow_unbounded_exponents`), valid string escapes (including surrogate pairs), and RFC 3629 UTF-8 multi-byte boundaries across split BPE tokens.
- **Rich Regular JSON Schema Support**: Supports regex `pattern`, built-in `format` (`uuid`, `date` with leap-year calendar validation, `date-time`, `email`, `ipv4`), `allOf` intersections, `minProperties`/`maxProperties`, Draft 2020-12 `$ref` sibling keywords, and active-stack cycle guarding for non-container `$ref`s.
- **Zero Dead States**: Co-reachable pruning guarantees every live DFA state can reach an accepting state; paired with byte-level BPE vocabularies, the allowed token mask is never empty.
- **Compressed Prefix Trie + Self-Loop Subtree Pruning**: Groups shared byte prefixes into flat `TrieNode` slices and skips entire pure-ASCII self-loop subtrees in `O(1)` using 64-bit byte-bucket summaries.
- **Lock-Free Per-State Bitmask Cache + Binary Serialization + Jump-Forward**: Uses `OnceLock<Box<[u64]>>` indexed by DFA state ID, fast binary `SMTK0001` / `SMGR0001` serialization to disk, and deterministic jump-forward decoding (`jump_forward_bytes` / `jump_forward_tokens`).

---

## Quickstart (Python / Hugging Face / Pydantic v2)

```python
from pydantic import BaseModel, Field
from transformers import AutoModelForCausalLM, AutoTokenizer
from schemamask import SchemaLogitsProcessor

class Report(BaseModel):
    id: str = Field(pattern=r"^[A-Z]{2}-[0-9]{3}$")
    score: int

model_id = "Qwen/Qwen2.5-7B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id)

processor = SchemaLogitsProcessor.from_pydantic(Report, tokenizer)
inputs = tokenizer("Return JSON:", return_tensors="pt")
out = model.generate(**inputs, logits_processor=[processor], max_new_tokens=64)
```

Also supports OpenAI `response_format` dicts (`SchemaLogitsProcessor.from_openai(...)`), binary grammar caching (`CompiledGrammar.save` / `SchemaLogitsProcessor.from_grammar_file`), and explicit multi-sequence tracking (`processor.process(input_ids, scores, sequence_ids=...)`).

### Sequence / Batch / Beam Behavior
- `SchemaLogitsProcessor` compares full token prefixes across `__call__` invocations, automatically resetting matchers when a new prompt begins (shorter, equal-length, or differing prefix) and cloning parent beam matchers during Hugging Face beam search (`num_beams > 1`).
- For continuous batching with dynamic slot reordering or independent requests that could share a finished prefix, pass explicit `sequence_ids=` to `processor.process(...)` or call `processor.reset()`.

---

## Ecosystem Bindings (`schemamask-c`, `schemamask-wasm`, Rust Samplers)

- **C ABI (`crates/schemamask-c`, [`include/schemamask.h`](crates/schemamask-c/include/schemamask.h))**: C99 `cdylib`/`staticlib` bindings with `SmLlamaTokenData` masking for `llama.cpp`, Go, Zig, and Swift.
- **WebAssembly (`crates/schemamask-wasm`)**: `wasm-bindgen` bindings (`WasmTokenizerIndex`, `WasmCompiledGrammar`, `WasmSchemaMatcher`) for browser / WebGPU / Node decoding.
- **Rust Inference Samplers (`schemamask_core::sampler::LogitsConstraint`)**: Zero-allocation `f32`/`f64`/sparse logit masking, `sample_greedy`, and `allowed_tokens` for `candle`, `mistral.rs`, and pure-Rust engines.

---

## Benchmarks

Measured on **`Qwen/Qwen2.5-7B-Instruct`** (`vocab_size = 151,665`, `169,096` compressed trie nodes).

**Hardware & Environment**:
- **CPU**: AMD Ryzen 7 7700X 8-Core Processor (16 logical cores)
- **OS**: Windows 11 (`10.0.26200`)
- **Toolchain**: `rustc 1.100.0` (`x86_64-pc-windows-gnu`, release LTO), Python `3.14.2`, NumPy `2.5.5`

### Python End-to-End Benchmarks (`benches/bench_python.py`)
- **Vocabulary index build time (`tokenizer.json`)**: `130.87 ms` | **Binary `SMTK0001` load**: `15.20 ms`
- **Peak RSS memory**: `132.12 MB`
- **`SchemaLogitsProcessor` (`NumPy float32`, batch=1, cached)**: `p50 = 23.30 µs`, `p95 = 36.20 µs`, `p99 = 59.50 µs`

| Schema | DFA States | Compile (ms) | Cold Mask p50 / p95 / p99 (µs) | Cached `fill_bitmask` p50 / p95 / p99 (µs) | Cached `apply_logits_mask` p50 / p95 / p99 (µs) |
|---|---:|---:|---:|---:|---:|
| `simple` | 97 | 0.63 | 2.3 / 7.6 / 26.5 | 0.50 / 1.00 / 2.80 | 17.60 / 23.20 / 39.10 |
| `nested` | 953 | 3.59 | 10.3 / 14.8 / 15.6 | 0.60 / 1.00 / 2.30 | 17.40 / 23.00 / 40.70 |
| `tool_call` | 1,955 | 12.49 | 5.7 / 928.6 / 1292.2 | 0.60 / 1.10 / 2.50 | 19.70 / 24.60 / 51.10 |

### Rust Criterion Benchmarks (`benches/mask_bench.rs`)

| Benchmark | Mean Estimate |
|---|---:|
| `dfa_compile/simple` | `204.62 µs` |
| `dfa_compile/nested` | `2.68 ms` |
| `dfa_compile/tool_call` | `8.26 ms` |
| `mask_compute/cold_start_state_nested` | `4.08 µs` |
| `mask_compute/cold_string_state_tool_call` | `662.18 µs` |
| `mask_compute/cached_fill_bitmask` | `232.26 ns` |
| `mask_compute/cached_apply_logits_mask` | `24.45 µs` |

Reproduce locally (and run head-to-head comparisons if `outlines-core`, `xgrammar`, or `llguidance` are installed):
```bash
cargo bench -p schemamask-core
python benches/bench_python.py
```

---

## Known Limitations

- **Bounded Recursion Depth**: Recursive `$ref` schemas and untyped `{}` subschemas are unrolled up to `max_depth` (default `8`) so the grammar compiles to a finite-state DFA without pushdown-automaton overhead.
- **Canonical Key Ordering on Large Objects**: Objects with `<= 5` properties within the NFA state budget (`4096` estimated states) accept arbitrary JSON key permutations; larger or deeply nested objects fall back to schema-declaration key ordering to prevent `2^N` state explosion.
- **Non-Regular / Value-Semantic JSON Schema Constraints**: Constraints that are non-context-free or numeric-range-dependent (`uniqueItems`, `minimum`/`maximum`, `multipleOf`, regex backreferences/lookarounds, and remote HTTP `$ref`s) are not enforced.
- **Bounded Numeric Exponents by Default**: JSON number exponents are capped at `<= 308` by default so standard IEEE-754 `f64` decoders (e.g., `serde_json`) do not fail with overflow; set `allow_unbounded_exponents = true` (`allow_unbounded_exponents=True` in Python) for full RFC 8259 `[eE][+-]?[0-9]+` exponents.

---

## License

MIT — see [LICENSE](LICENSE).
