"""Reproducible Python latency, memory, and head-to-head benchmarks for schemamask."""

from __future__ import annotations

import argparse
import ctypes
import importlib.util
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TOKENIZER_PATH = ROOT / ".cache" / "qwen25" / "tokenizer.json"

SIMPLE_SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"enum": ["yes", "no", "unknown"]},
        "confidence": {"type": "number"},
    },
    "required": ["answer", "confidence"],
}

NESTED_SCHEMA = {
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
                    "maxItems": 4,
                },
            },
            "required": ["id", "name", "roles"],
        },
        "verified": {"type": "boolean"},
    },
    "required": ["user", "verified"],
}

TOOL_CALL_SCHEMA = {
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
                            "value": {"type": ["string", "number", "boolean", "null"]},
                        },
                        "required": ["field", "op", "value"],
                    },
                    "maxItems": 5,
                },
                "limit": {"type": "integer"},
                "offset": {"type": "integer"},
            },
            "required": ["query"],
        },
        "metadata": {
            "type": "object",
            "properties": {
                "trace_id": {"type": "string"},
                "caller": {"type": "string"},
            },
            "required": ["trace_id"],
        },
    },
    "required": ["tool_name", "request_id", "arguments"],
}

SCHEMAS: dict[str, dict[str, Any]] = {
    "simple": SIMPLE_SCHEMA,
    "nested": NESTED_SCHEMA,
    "tool_call": TOOL_CALL_SCHEMA,
}

SAMPLE_TOOL_JSON = json.dumps(
    {
        "tool_name": "search_codebase",
        "request_id": "req-123",
        "arguments": {"query": "grammar dfa"},
    }
)


def get_peak_rss_mb() -> float:
    if sys.platform == "win32":
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi.GetProcessMemoryInfo.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
            ctypes.c_ulong,
        ]
        psapi.GetProcessMemoryInfo.restype = ctypes.c_bool
        handle = kernel32.GetCurrentProcess()
        if psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return counters.PeakWorkingSetSize / (1024.0 * 1024.0)
        return 0.0
    import resource

    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return usage / (1024.0 * 1024.0)
    return usage / 1024.0


def ensure_tokenizer() -> Path:
    if TOKENIZER_PATH.exists():
        return TOKENIZER_PATH
    from huggingface_hub import hf_hub_download

    TOKENIZER_PATH.parent.mkdir(parents=True, exist_ok=True)
    hf_hub_download(
        "Qwen/Qwen2.5-7B-Instruct",
        "tokenizer.json",
        local_dir=str(TOKENIZER_PATH.parent),
    )
    return TOKENIZER_PATH


def percentile_us(samples_ns: list[int], q: float) -> float:
    if not samples_ns:
        return 0.0
    s = sorted(samples_ns)
    idx = min(len(s) - 1, int(round((q / 100.0) * (len(s) - 1))))
    return s[idx] / 1_000.0


def _build_hf_fast_tokenizer(tok_path: Path) -> Any:
    """Builds a `transformers.PreTrainedTokenizerFast` from local `tokenizer.json` without network."""
    from tokenizers import Tokenizer
    from transformers import PreTrainedTokenizerFast

    hf_tok = Tokenizer.from_file(str(tok_path))
    eos_id = hf_tok.token_to_id("<|im_end|>")
    eos_tok = hf_tok.id_to_token(eos_id) if eos_id is not None else "<|endoftext|>"
    return PreTrainedTokenizerFast(tokenizer_object=hf_tok, eos_token=eos_tok)


def run_schemamask_benchmark(tok_path: Path, iters: int, repeats: int) -> dict[str, Any]:
    from tokenizers import Tokenizer

    from schemamask import CompiledGrammar, SchemaLogitsProcessor, TokenizerIndex

    hf_tok = Tokenizer.from_file(str(tok_path))
    eos_id = hf_tok.token_to_id("<|im_end|>")
    sample_ids = hf_tok.encode(SAMPLE_TOOL_JSON, add_special_tokens=False).ids

    t0 = time.perf_counter()
    tok = TokenizerIndex.from_file(str(tok_path), eos_token_id=eos_id)
    vocab_build_ms = (time.perf_counter() - t0) * 1000.0

    # Measure binary TokenizerIndex load latency too.
    with tempfile.NamedTemporaryFile(suffix=".smtk", delete=False) as tf:
        smtk_path = tf.name
    try:
        tok.save(smtk_path)
        t_load0 = time.perf_counter()
        _ = TokenizerIndex.load(smtk_path)
        vocab_binary_load_ms = (time.perf_counter() - t_load0) * 1000.0
    finally:
        if os.path.exists(smtk_path):
            os.remove(smtk_path)

    schema_results: dict[str, dict[str, Any]] = {}
    for name, schema in SCHEMAS.items():
        s_json = json.dumps(schema)
        t_start = time.perf_counter()
        g = CompiledGrammar.from_schema(s_json, tok)
        compile_ms = (time.perf_counter() - t_start) * 1000.0

        traj = sample_ids if name == "tool_call" else []
        cold_ns: list[int] = []
        bitmask = np.empty(tok.bitmask_len, dtype=np.uint64)
        for _ in range(repeats):
            cg = CompiledGrammar.from_schema(s_json, tok)
            m = cg.matcher()
            for tid in traj:
                t_a = time.perf_counter_ns()
                m.fill_bitmask(bitmask)
                t_b = time.perf_counter_ns()
                cold_ns.append(t_b - t_a)
                m.advance_token(tid)
            t_a = time.perf_counter_ns()
            m.fill_bitmask(bitmask)
            t_b = time.perf_counter_ns()
            cold_ns.append(t_b - t_a)

        m_warm = g.matcher()
        logits = np.zeros(tok.vocab_size, dtype=np.float32)
        m_warm.fill_bitmask(bitmask)
        fill_ns: list[int] = []
        logits_ns: list[int] = []
        for _ in range(iters):
            t_a = time.perf_counter_ns()
            m_warm.fill_bitmask(bitmask)
            t_b = time.perf_counter_ns()
            fill_ns.append(t_b - t_a)

            t_c = time.perf_counter_ns()
            m_warm.apply_logits_mask(logits)
            t_d = time.perf_counter_ns()
            logits_ns.append(t_d - t_c)

        schema_results[name] = {
            "states": g.num_states,
            "compile_ms": compile_ms,
            "cold_p50_us": percentile_us(cold_ns, 50),
            "cold_p95_us": percentile_us(cold_ns, 95),
            "cold_p99_us": percentile_us(cold_ns, 99),
            "cached_p50_us": percentile_us(fill_ns, 50),
            "cached_p95_us": percentile_us(fill_ns, 95),
            "cached_p99_us": percentile_us(fill_ns, 99),
            "logits_p50_us": percentile_us(logits_ns, 50),
            "logits_p95_us": percentile_us(logits_ns, 95),
            "logits_p99_us": percentile_us(logits_ns, 99),
        }

    # End-to-end SchemaLogitsProcessor step latency (cached)
    proc = SchemaLogitsProcessor(TOOL_CALL_SCHEMA, tok, precompute=True)
    input_ids = np.array([[1, 2, 3]], dtype=np.int64)
    scores = np.zeros((1, tok.vocab_size), dtype=np.float32)
    proc_ns: list[int] = []
    proc(input_ids, scores)
    for _ in range(min(2000, iters)):
        proc.reset()
        t_a = time.perf_counter_ns()
        proc(input_ids, scores)
        t_b = time.perf_counter_ns()
        proc_ns.append(t_b - t_a)

    return {
        "engine": "schemamask",
        "vocab_size": tok.vocab_size,
        "trie_nodes": tok.num_trie_nodes,
        "index_build_ms": vocab_build_ms,
        "index_binary_load_ms": vocab_binary_load_ms,
        "peak_rss_mb": get_peak_rss_mb(),
        "processor_p50_us": percentile_us(proc_ns, 50),
        "processor_p95_us": percentile_us(proc_ns, 95),
        "processor_p99_us": percentile_us(proc_ns, 99),
        "schemas": schema_results,
    }


def run_xgrammar_benchmark(tok_path: Path, iters: int, repeats: int) -> dict[str, Any]:
    import xgrammar as xgr
    from tokenizers import Tokenizer

    hf_tok = Tokenizer.from_file(str(tok_path))
    sample_ids = hf_tok.encode(SAMPLE_TOOL_JSON, add_special_tokens=False).ids

    t0 = time.perf_counter()
    if importlib.util.find_spec("transformers") is not None:
        fast_tok = _build_hf_fast_tokenizer(tok_path)
        tok_info = xgr.TokenizerInfo.from_huggingface(fast_tok)
    else:
        vocab_dict = hf_tok.get_vocab()
        vocab_size = max(vocab_dict.values()) + 1
        encoded_vocab = [""] * vocab_size
        for s, idx in vocab_dict.items():
            encoded_vocab[idx] = s
        eos_id = hf_tok.token_to_id("<|im_end|>")
        stop_ids = [eos_id] if eos_id is not None else []
        tok_info = xgr.TokenizerInfo(
            encoded_vocab,
            vocab_type=xgr.VocabType.BYTE_LEVEL,
            vocab_size=vocab_size,
            stop_token_ids=stop_ids,
        )
    compiler = xgr.GrammarCompiler(tok_info, cache_enabled=False)
    index_build_ms = (time.perf_counter() - t0) * 1000.0

    bitmask = xgr.allocate_token_bitmask(1, tok_info.vocab_size)
    schema_results: dict[str, dict[str, Any]] = {}

    for name, schema in SCHEMAS.items():
        s_json = json.dumps(schema)
        t_start = time.perf_counter()
        compiled = compiler.compile_json_schema(s_json)
        compile_ms = (time.perf_counter() - t_start) * 1000.0

        traj = sample_ids if name == "tool_call" else []
        cold_ns: list[int] = []
        for _ in range(repeats):
            fresh_compiler = xgr.GrammarCompiler(tok_info, cache_enabled=False)
            cg = fresh_compiler.compile_json_schema(s_json)
            m = xgr.GrammarMatcher(cg)
            for tid in traj:
                t_a = time.perf_counter_ns()
                m.fill_next_token_bitmask(bitmask)
                t_b = time.perf_counter_ns()
                cold_ns.append(t_b - t_a)
                m.accept_token(tid)
            t_a = time.perf_counter_ns()
            m.fill_next_token_bitmask(bitmask)
            t_b = time.perf_counter_ns()
            cold_ns.append(t_b - t_a)

        m_warm = xgr.GrammarMatcher(compiled)
        m_warm.fill_next_token_bitmask(bitmask)
        cached_ns: list[int] = []
        for _ in range(iters):
            t_a = time.perf_counter_ns()
            m_warm.fill_next_token_bitmask(bitmask)
            t_b = time.perf_counter_ns()
            cached_ns.append(t_b - t_a)

        schema_results[name] = {
            "states": "-",
            "compile_ms": compile_ms,
            "cold_p50_us": percentile_us(cold_ns, 50),
            "cold_p95_us": percentile_us(cold_ns, 95),
            "cold_p99_us": percentile_us(cold_ns, 99),
            "cached_p50_us": percentile_us(cached_ns, 50),
            "cached_p95_us": percentile_us(cached_ns, 95),
            "cached_p99_us": percentile_us(cached_ns, 99),
        }

    return {
        "engine": "xgrammar",
        "vocab_size": tok_info.vocab_size,
        "index_build_ms": index_build_ms,
        "peak_rss_mb": get_peak_rss_mb(),
        "schemas": schema_results,
    }


def run_llguidance_benchmark(tok_path: Path, iters: int, repeats: int) -> dict[str, Any]:
    import llguidance as lg
    import llguidance.hf as lg_hf
    from tokenizers import Tokenizer

    hf_tok = Tokenizer.from_file(str(tok_path))
    sample_ids = hf_tok.encode(SAMPLE_TOOL_JSON, add_special_tokens=False).ids

    t0 = time.perf_counter()
    if importlib.util.find_spec("transformers") is not None:
        fast_tok = _build_hf_fast_tokenizer(tok_path)
        llg_tok = lg_hf.from_tokenizer(fast_tok)
    else:
        llg_tok = lg_hf.from_tokenizer(hf_tok)
    index_build_ms = (time.perf_counter() - t0) * 1000.0

    schema_results: dict[str, dict[str, Any]] = {}
    for name, schema in SCHEMAS.items():
        s_json = json.dumps(schema)
        t_start = time.perf_counter()
        grammar_str = lg.LLMatcher.grammar_from_json_schema(s_json)
        m = lg.LLMatcher(llg_tok, grammar_str, log_level=0)
        compile_ms = (time.perf_counter() - t_start) * 1000.0

        traj = sample_ids if name == "tool_call" else []
        cold_ns: list[int] = []
        for _ in range(repeats):
            mc = lg.LLMatcher(llg_tok, lg.LLMatcher.grammar_from_json_schema(s_json), log_level=0)
            for tid in traj:
                t_a = time.perf_counter_ns()
                mc.compute_bitmask()
                t_b = time.perf_counter_ns()
                cold_ns.append(t_b - t_a)
                mc.consume_token(tid)
            t_a = time.perf_counter_ns()
            mc.compute_bitmask()
            t_b = time.perf_counter_ns()
            cold_ns.append(t_b - t_a)

        m.compute_bitmask()
        cached_ns: list[int] = []
        for _ in range(iters):
            t_a = time.perf_counter_ns()
            m.compute_bitmask()
            t_b = time.perf_counter_ns()
            cached_ns.append(t_b - t_a)

        schema_results[name] = {
            "states": "-",
            "compile_ms": compile_ms,
            "cold_p50_us": percentile_us(cold_ns, 50),
            "cold_p95_us": percentile_us(cold_ns, 95),
            "cold_p99_us": percentile_us(cold_ns, 99),
            "cached_p50_us": percentile_us(cached_ns, 50),
            "cached_p95_us": percentile_us(cached_ns, 95),
            "cached_p99_us": percentile_us(cached_ns, 99),
        }

    return {
        "engine": "llguidance",
        "vocab_size": llg_tok.vocab_size,
        "index_build_ms": index_build_ms,
        "peak_rss_mb": get_peak_rss_mb(),
        "schemas": schema_results,
    }


def _build_outlines_vocabulary(tok_path: Path) -> Any:
    from outlines_core.fsm.guide import Vocabulary
    from tokenizers import Tokenizer

    hf_tok = Tokenizer.from_file(str(tok_path))
    if hasattr(Vocabulary, "from_pretrained") and importlib.util.find_spec("transformers") is not None:
        # Build directly from local token map if Vocabulary(eos_token_id, map) is available
        pass
    vocab_dict = hf_tok.get_vocab()
    eos_id = hf_tok.token_to_id("<|im_end|>")
    if eos_id is None:
        eos_id = hf_tok.token_to_id("<|endoftext|>") or 0
    mapping = {tok_str: [idx] for tok_str, idx in vocab_dict.items()}
    return Vocabulary(eos_id, mapping), hf_tok


def run_outlines_benchmark(tok_path: Path, iters: int, repeats: int) -> dict[str, Any]:
    from outlines_core.fsm.guide import Guide, Index
    from outlines_core.json_schema import build_regex_from_schema

    t0 = time.perf_counter()
    vocabulary, hf_tok = _build_outlines_vocabulary(tok_path)
    index_build_ms = (time.perf_counter() - t0) * 1000.0
    sample_ids = hf_tok.encode(SAMPLE_TOOL_JSON, add_special_tokens=False).ids

    schema_results: dict[str, dict[str, Any]] = {}
    for name, schema in SCHEMAS.items():
        s_json = json.dumps(schema)
        t_start = time.perf_counter()
        regex = build_regex_from_schema(s_json)
        index = Index(regex, vocabulary)
        guide = Guide(index)
        compile_ms = (time.perf_counter() - t_start) * 1000.0

        traj = sample_ids if name == "tool_call" else []
        cold_ns: list[int] = []
        for _ in range(repeats):
            g_cold = Guide(index)
            for tid in traj:
                t_a = time.perf_counter_ns()
                g_cold.get_tokens()
                t_b = time.perf_counter_ns()
                cold_ns.append(t_b - t_a)
                g_cold.advance(tid)
            t_a = time.perf_counter_ns()
            g_cold.get_tokens()
            t_b = time.perf_counter_ns()
            cold_ns.append(t_b - t_a)

        guide.get_tokens()
        cached_ns: list[int] = []
        for _ in range(iters):
            t_a = time.perf_counter_ns()
            guide.get_tokens()
            t_b = time.perf_counter_ns()
            cached_ns.append(t_b - t_a)

        schema_results[name] = {
            "states": len(index.get_transitions()) if hasattr(index, "get_transitions") else "-",
            "compile_ms": compile_ms,
            "cold_p50_us": percentile_us(cold_ns, 50),
            "cold_p95_us": percentile_us(cold_ns, 95),
            "cold_p99_us": percentile_us(cold_ns, 99),
            "cached_p50_us": percentile_us(cached_ns, 50),
            "cached_p95_us": percentile_us(cached_ns, 95),
            "cached_p99_us": percentile_us(cached_ns, 99),
        }

    return {
        "engine": "outlines",
        "vocab_size": hf_tok.get_vocab_size(),
        "index_build_ms": index_build_ms,
        "peak_rss_mb": get_peak_rss_mb(),
        "schemas": schema_results,
    }


def detect_available_engines() -> list[str]:
    engines = ["schemamask"]
    if importlib.util.find_spec("outlines_core") is not None:
        engines.append("outlines")
    if importlib.util.find_spec("xgrammar") is not None:
        engines.append("xgrammar")
    if importlib.util.find_spec("llguidance") is not None:
        engines.append("llguidance")
    return engines


def run_engine(engine: str, tok_path: Path, iters: int, repeats: int) -> dict[str, Any]:
    if engine == "schemamask":
        return run_schemamask_benchmark(tok_path, iters, repeats)
    if engine == "outlines":
        return run_outlines_benchmark(tok_path, iters, repeats)
    if engine == "xgrammar":
        return run_xgrammar_benchmark(tok_path, iters, repeats)
    if engine == "llguidance":
        return run_llguidance_benchmark(tok_path, iters, repeats)
    raise ValueError(f"unknown engine: {engine}")


def print_single_schemamask_summary(res: dict[str, Any]) -> None:
    print("=== Environment ===")
    print(f"Python: {platform.python_version()} | OS: {platform.platform()} | CPU cores: {os.cpu_count()}")
    print(
        f"Tokenizer: Qwen/Qwen2.5-7B-Instruct | vocab_size={res['vocab_size']} | "
        f"trie_nodes={res['trie_nodes']}"
    )
    print(
        f"Vocab index build: {res['index_build_ms']:.2f} ms | "
        f"Binary SMTK load: {res['index_binary_load_ms']:.2f} ms\n"
    )

    print("=== Schema Compile & Masking Latency (schemamask) ===")
    print(
        f"{'Schema':<12} | {'States':>6} | {'Compile(ms)':>11} | "
        f"{'Cold p50/p95/p99(us)':>22} | {'Cached Mask p50/p95/p99(us)':>27} | "
        f"{'Cached Logits p50/p95/p99(us)':>29}"
    )
    print("-" * 122)
    for name, s in res["schemas"].items():
        print(
            f"{name:<12} | {s['states']:>6} | {s['compile_ms']:>11.2f} | "
            f"{s['cold_p50_us']:>6.1f} / {s['cold_p95_us']:>6.1f} / {s['cold_p99_us']:>6.1f} | "
            f"{s['cached_p50_us']:>7.2f} / {s['cached_p95_us']:>7.2f} / {s['cached_p99_us']:>7.2f} | "
            f"{s['logits_p50_us']:>8.2f} / {s['logits_p95_us']:>8.2f} / {s['logits_p99_us']:>8.2f}"
        )

    print(
        f"\nSchemaLogitsProcessor (NumPy float32, batch=1) p50={res['processor_p50_us']:.2f} us, "
        f"p95={res['processor_p95_us']:.2f} us, p99={res['processor_p99_us']:.2f} us"
    )
    print(f"Peak RSS memory: {res['peak_rss_mb']:.2f} MB")


def print_head_to_head_table(results: list[dict[str, Any]]) -> None:
    print("\n=== Head-to-Head Comparison (Isolated Subprocess Peak RSS) ===")
    print(f"{'Engine':<14} | {'Vocab Build (ms)':>16} | {'Peak RSS (MB)':>14}")
    print("-" * 50)
    for r in results:
        print(f"{r['engine']:<14} | {r['index_build_ms']:>16.2f} | {r['peak_rss_mb']:>14.2f}")

    print(
        f"\n{'Schema':<10} | {'Engine':<12} | {'Compile(ms)':>11} | "
        f"{'Cold p50/p95/p99(us)':>22} | {'Cached p50/p95/p99(us)':>24}"
    )
    print("-" * 92)
    for schema_name in SCHEMAS:
        for r in results:
            if schema_name not in r["schemas"]:
                continue
            s = r["schemas"][schema_name]
            print(
                f"{schema_name:<10} | {r['engine']:<12} | {s['compile_ms']:>11.2f} | "
                f"{s['cold_p50_us']:>6.1f} / {s['cold_p95_us']:>6.1f} / {s['cold_p99_us']:>6.1f} | "
                f"{s['cached_p50_us']:>6.2f} / {s['cached_p95_us']:>6.2f} / {s['cached_p99_us']:>6.2f}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="schemamask Python benchmark suite")
    parser.add_argument("--engine", choices=["schemamask", "outlines", "xgrammar", "llguidance"])
    parser.add_argument("--json", action="store_true", help="Emit JSON output (for subprocess runner)")
    parser.add_argument("--iters", type=int, default=5000, help="Cached mask benchmark iterations")
    parser.add_argument("--repeats", type=int, default=30, help="Cold mask benchmark repeats")
    parser.add_argument(
        "--baselines",
        nargs="*",
        choices=["outlines", "xgrammar", "llguidance"],
        default=None,
        help="Optional baseline engines to compare against",
    )
    args = parser.parse_args()

    tok_path = ensure_tokenizer()

    if args.engine is not None:
        res = run_engine(args.engine, tok_path, args.iters, args.repeats)
        if args.json:
            print(json.dumps(res))
        elif args.engine == "schemamask":
            print_single_schemamask_summary(res)
        else:
            print_head_to_head_table([res])
        return

    available = detect_available_engines()
    target_baselines = args.baselines if args.baselines is not None else [e for e in available if e != "schemamask"]
    engines_to_run = ["schemamask"] + [e for e in target_baselines if e in available]

    results: list[dict[str, Any]] = []
    errors: dict[str, str] = {}
    for eng in engines_to_run:
        proc = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--engine",
                eng,
                "--json",
                "--iters",
                str(args.iters),
                "--repeats",
                str(args.repeats),
            ],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            errors[eng] = (proc.stderr or proc.stdout).strip()
            continue
        results.append(json.loads(proc.stdout))

    sm_res = next((r for r in results if r["engine"] == "schemamask"), None)
    if sm_res is not None:
        print_single_schemamask_summary(sm_res)

    if len(results) > 1:
        print_head_to_head_table(results)
    else:
        missing = [e for e in ("outlines_core", "xgrammar", "llguidance") if importlib.util.find_spec(e) is None]
        if missing:
            print(f"\n[Head-to-head baselines not installed: {', '.join(missing)}]")
            print("To enable head-to-head comparison, run: pip install outlines-core xgrammar llguidance")

    for eng, err in errors.items():
        print(f"\n[Baseline `{eng}` failed: {err}]", file=sys.stderr)


if __name__ == "__main__":
    main()
