import json
import os
from pathlib import Path
from typing import Any

import jsonschema
import numpy as np
import pytest
from tokenizers import Tokenizer

import schemamask
from schemamask import (
    CompiledGrammar,
    SchemaLogitsProcessor,
    SchemaMatcher,
    TokenizerIndex,
    apply_batch_logits_mask,
    extract_json_schema,
)

ROOT = Path(__file__).resolve().parent.parent
QWEN_TOKENIZER_PATH = ROOT / ".cache" / "qwen25" / "tokenizer.json"


def _build_gpt2_bytes_to_unicode() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def _build_synthetic_bpe_tokenizer_json() -> tuple[str, int, int]:
    b2u = _build_gpt2_bytes_to_unicode()
    vocab: dict[str, int] = {}
    next_id = 0

    for b in range(256):
        vocab[b2u[b]] = next_id
        next_id += 1

    multi_tokens = [
        b'": "',
        b'": ',
        b'"},\n  "',
        b'},\n  "',
        b'\n  "',
        b"  ",
        b"true,",
        b"false,",
        b"null,",
        b"true",
        b"false",
        b"null",
        b'{"',
        b'"}',
        b'["',
        b'": [',
        b'": {',
        b'", "',
        b'",',
        b": ",
        b", ",
        b"tool_name",
        b"search_codebase",
        b"run_sql",
        b"yes",
        b"no",
        b"hello",
        b"world",
        b"2026-",
        b"192.168.",
        b"example.com",
        b'"\xf0\x9f',
        b'\x98\x80"',
    ]
    for tok in multi_tokens:
        s = "".join(b2u[b] for b in tok)
        if s not in vocab:
            vocab[s] = next_id
            next_id += 1

    bos_id = next_id
    eos_id = next_id + 1
    pad_id = next_id + 2
    obj = {
        "version": "1.0",
        "added_tokens": [
            {"id": bos_id, "content": "<|im_start|>", "special": True},
            {"id": eos_id, "content": "<|im_end|>", "special": True},
            {"id": pad_id, "content": "<|pad|>", "special": True},
        ],
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False},
        "decoder": {"type": "ByteLevel", "add_prefix_space": False},
        "model": {"type": "BPE", "vocab": vocab, "merges": []},
    }
    return json.dumps(obj), eos_id, pad_id


def _ensure_qwen_tokenizer_or_skip() -> Path:
    if QWEN_TOKENIZER_PATH.exists():
        return QWEN_TOKENIZER_PATH
    if os.environ.get("SCHEMAMASK_OFFLINE", "").lower() in {"1", "true", "yes"}:
        pytest.skip("Qwen2.5 tokenizer not cached and SCHEMAMASK_OFFLINE is set")
    try:
        from huggingface_hub import hf_hub_download

        QWEN_TOKENIZER_PATH.parent.mkdir(parents=True, exist_ok=True)
        hf_hub_download(
            "Qwen/Qwen2.5-7B-Instruct",
            "tokenizer.json",
            local_dir=str(QWEN_TOKENIZER_PATH.parent),
        )
    except Exception as exc:
        pytest.skip(f"Qwen2.5 tokenizer unavailable offline ({exc})")
    return QWEN_TOKENIZER_PATH


@pytest.fixture(scope="module")
def synthetic_index() -> tuple[TokenizerIndex, int, int]:
    tok_json, eos_id, pad_id = _build_synthetic_bpe_tokenizer_json()
    return TokenizerIndex.from_json_str(tok_json, eos_token_id=eos_id), eos_id, pad_id


@pytest.fixture(scope="module")
def qwen_hf_tokenizer() -> Tokenizer:
    path = _ensure_qwen_tokenizer_or_skip()
    return Tokenizer.from_file(str(path))


@pytest.fixture(scope="module")
def qwen_index(qwen_hf_tokenizer: Tokenizer) -> TokenizerIndex:
    eos_id = qwen_hf_tokenizer.token_to_id("<|im_end|>")
    assert eos_id is not None
    return TokenizerIndex.from_file(str(QWEN_TOKENIZER_PATH), eos_token_id=eos_id)


def _allowed_ids_from_u64_mask(mask: np.ndarray, vocab_size: int) -> np.ndarray:
    u8_view = mask.view(np.uint8)
    bits = np.unpackbits(u8_view, bitorder="little")[:vocab_size]
    return np.flatnonzero(bits)


def _guided_random_decode(
    grammar: CompiledGrammar,
    index: TokenizerIndex,
    rng: np.random.Generator,
    *,
    max_steps: int = 512,
    prefer_non_ws: bool = True,
) -> dict[str, Any]:
    eos_id = index.primary_eos_token_id
    assert eos_id is not None
    vocab_size = index.vocab_size
    ws_bytes = set(b" \t\n\r")
    is_pure_ws = np.zeros(vocab_size, dtype=bool)
    for tid in range(vocab_size):
        if not index.is_special(tid):
            tb = index.token_bytes(tid)
            if tb and all(b in ws_bytes for b in tb):
                is_pure_ws[tid] = True

    matcher = grammar.matcher()
    mask_buf = np.empty(grammar.bitmask_len, dtype=np.uint64)
    tokens: list[int] = []
    consec_ws = 0

    for step in range(max_steps):
        matcher.fill_bitmask(mask_buf)
        allowed = _allowed_ids_from_u64_mask(mask_buf, vocab_size)
        assert len(allowed) > 0, f"empty bitmask at step {step}"

        if (step > 40 or not prefer_non_ws) and matcher.is_complete():
            choice = eos_id
        else:
            non_ws = allowed[~is_pure_ws[allowed]]
            if prefer_non_ws and len(non_ws) > 0 and (consec_ws >= 2 or rng.random() < 0.85):
                choice = int(non_ws[int(rng.integers(0, len(non_ws)))])
            else:
                choice = int(allowed[int(rng.integers(0, len(allowed)))])

        consec_ws = consec_ws + 1 if is_pure_ws[choice] else 0
        matcher.advance_token(choice)
        if choice == eos_id:
            break
        tokens.append(choice)
    else:
        pytest.fail(f"did not reach EOS within {max_steps} steps")

    raw_bytes = bytes(index.decode_bytes(tokens))
    return json.loads(raw_bytes.decode("utf-8"))


# ---------------------------------------------------------------------------
# Always-offline synthetic tokenizer tests (run in CI without network/cache)
# ---------------------------------------------------------------------------


def test_offline_synthetic_masking_serialization_and_jump_forward(
    synthetic_index: tuple[TokenizerIndex, int, int], tmp_path: Path
) -> None:
    index, eos_id, _ = synthetic_index
    schema = {
        "type": "object",
        "properties": {
            "tool_name": {"enum": ["search_codebase", "run_sql"]},
            "p2": {"type": "integer"},
            "p3": {"type": "boolean"},
            "p4": {"type": "string"},
            "p5": {"type": "null"},
            "p6": {"type": "integer"},
        },
        "required": ["tool_name", "p2"],
    }
    grammar = CompiledGrammar.from_schema(json.dumps(schema), index, precompute=True)

    # Binary save/load for TokenizerIndex and CompiledGrammar
    tok_file = tmp_path / "tok.smtk"
    index.save(str(tok_file))
    reloaded_tok = TokenizerIndex.load(str(tok_file))
    assert reloaded_tok.vocab_size == index.vocab_size
    assert reloaded_tok.fingerprint == index.fingerprint

    grammar_full_file = tmp_path / "grammar_full.smgr"
    grammar.save(str(grammar_full_file), include_tokenizer=True)
    reloaded_full = CompiledGrammar.load(str(grammar_full_file))
    assert reloaded_full.cached_states_count == grammar.num_states

    grammar_slim_file = tmp_path / "grammar_slim.smgr"
    grammar.save(str(grammar_slim_file), include_tokenizer=False)
    assert grammar_slim_file.stat().st_size < grammar_full_file.stat().st_size
    reloaded_slim = CompiledGrammar.load(str(grammar_slim_file), tokenizer=reloaded_tok)
    assert reloaded_slim.num_states == grammar.num_states

    # Jump-forward decoding
    proc = SchemaLogitsProcessor.from_grammar_file(grammar_full_file)
    jumped_tids = proc.jump_forward_tokens()
    assert index.decode_bytes(jumped_tids) == b'{"tool_name": "'

    m = reloaded_slim.matcher()
    assert m.peek_jump_forward_bytes() == b'{"tool_name": "'
    assert m.jump_forward_bytes() == b'{"tool_name": "'
    m.advance_bytes(b'run_sql", "p2": 42}')
    assert m.is_complete()
    m.advance_token(eos_id)
    assert m.is_finished()


def test_offline_regex_formats_allof_pydantic_and_openai(
    synthetic_index: tuple[TokenizerIndex, int, int]
) -> None:
    index, _, _ = synthetic_index

    class MockPydanticModel:
        @classmethod
        def model_json_schema(cls) -> dict[str, Any]:
            return {
                "$defs": {
                    "Meta": {
                        "type": "object",
                        "title": "Meta",
                        "properties": {
                            "id": {"type": "string", "format": "uuid"},
                            "created": {"type": "string", "format": "date"},
                            "ts": {"type": "string", "format": "date-time"},
                            "contact": {"type": "string", "format": "email"},
                            "ip": {"type": "string", "format": "ipv4"},
                        },
                        "required": ["id", "created", "ts", "contact", "ip"],
                    }
                },
                "type": "object",
                "title": "Envelope",
                "properties": {
                    "code": {"type": "string", "pattern": "^[A-Z]{2}-[0-9]{3}$"},
                    "meta": {
                        "allOf": [{"$ref": "#/$defs/Meta"}],
                        "description": "Metadata field emitted by Pydantic v2",
                        "default": None,
                    },
                    "tags": {
                        "type": "object",
                        "additionalProperties": {"type": "boolean"},
                        "minProperties": 1,
                        "maxProperties": 2,
                    },
                },
                "required": ["code", "meta", "tags"],
            }

    # Test SchemaLogitsProcessor.from_pydantic and OpenAI response_format
    proc_pyd = SchemaLogitsProcessor.from_pydantic(MockPydanticModel, index)
    raw_schema = MockPydanticModel.model_json_schema()
    openai_rf = {
        "type": "json_schema",
        "json_schema": {"name": "Envelope", "strict": True, "schema": raw_schema},
    }
    assert extract_json_schema(openai_rf) == raw_schema
    proc_oai = SchemaLogitsProcessor.from_openai(openai_rf, index)
    assert proc_oai.grammar.num_states == proc_pyd.grammar.num_states

    # Guided random generation across the Pydantic schema validated by Draft202012Validator + FormatChecker
    rng = np.random.default_rng(12345)
    validator = jsonschema.Draft202012Validator(
        raw_schema, format_checker=jsonschema.FormatChecker()
    )
    for _ in range(25):
        parsed = _guided_random_decode(proc_pyd.grammar, index, rng, max_steps=4096)
        validator.validate(parsed)

    # Also test real pydantic if installed
    try:
        import pydantic as pyd_mod
    except ImportError:
        pyd_mod = None
    if pyd_mod is not None:
        class Inner(pyd_mod.BaseModel):
            tag: str = pyd_mod.Field(pattern=r"^[a-z]{3}$")

        class Outer(pyd_mod.BaseModel):
            inner: Inner = pyd_mod.Field(description="nested")
            count: int

        proc_real = SchemaLogitsProcessor.from_pydantic(Outer, index)
        assert proc_real.grammar.accepts('{"inner": {"tag": "abc"}, "count": 5}')
        assert not proc_real.grammar.accepts('{"inner": {"tag": "ABC"}, "count": 5}')


def test_offline_logits_processor_auto_reset_beam_and_sequence_ids(
    synthetic_index: tuple[TokenizerIndex, int, int]
) -> None:
    index, eos_id, pad_id = synthetic_index
    schema = {
        "type": "object",
        "properties": {"ans": {"enum": ["yes", "no"]}, "n": {"type": "integer"}},
        "required": ["ans", "n"],
    }
    proc = SchemaLogitsProcessor(schema, index, pad_token_id=pad_id)
    vocab = index.vocab_size

    def _tok(b: bytes) -> int:
        for tid in range(vocab):
            if not index.is_special(tid) and index.token_bytes(tid) == b:
                return tid
        raise AssertionError(f"missing token {b!r}")

    # 1. Sequence 1 (prompt len 3)
    p1 = np.array([[10, 11, 12]], dtype=np.int64)
    scores = np.zeros((1, vocab), dtype=np.float32)
    proc(p1, scores)
    assert proc.matchers[0].current_state == 0

    t_open = _tok(b'{"')
    p1_s1 = np.array([[10, 11, 12, t_open]], dtype=np.int64)
    proc(p1_s1, scores)
    state_after_open = proc.matchers[0].current_state
    assert state_after_open != 0

    # 2. New shorter prompt (len 2) -> must auto-reset to state 0!
    p2 = np.array([[99, 100]], dtype=np.int64)
    proc(p2, scores)
    assert proc.matchers[0].current_state == 0

    # 3. New equal-length prompt with different tokens (len 2) -> must auto-reset to state 0!
    proc(np.array([[99, 100, t_open]], dtype=np.int64), scores)
    assert proc.matchers[0].current_state == state_after_open
    proc(np.array([[55, 56, 57]], dtype=np.int64), scores)
    assert proc.matchers[0].current_state == 0

    # 4. New longer prompt (len 5) with different prefix -> must auto-reset (and NOT feed prompt token)!
    proc(np.array([[55, 56, 57, t_open]], dtype=np.int64), scores)
    assert proc.matchers[0].current_state == state_after_open
    proc(np.array([[1, 2, 3, 4, 5]], dtype=np.int64), scores)
    assert proc.matchers[0].current_state == 0

    # 5. Beam search reordering: batch expands 1 -> 2 beams, then reorders beams!
    proc.reset()
    t_a, t_n, t_s = _tok(b"a"), _tok(b"n"), _tok(b"s")
    t_no = _tok(b"no")
    t_yes = _tok(b"yes")
    proc(np.array([[7, 8]], dtype=np.int64), np.zeros((1, vocab), dtype=np.float32))
    # Two beams both branch from [7, 8]
    beam_ids = np.array([[7, 8, t_open], [7, 8, _tok(b"{")]], dtype=np.int64)
    proc(beam_ids, np.zeros((2, vocab), dtype=np.float32))
    # Now beam 0 adopts parent beam 1 (`[7, 8, {]`) + `"` + `n`, while beam 1 adopts parent 0 (`[7, 8, {"]`) + `ans": "`
    beam_ids_2 = np.array(
        [
            [7, 8, _tok(b"{"), _tok(b'"'), t_n, _tok(b'": '), _tok(b"1")],
            [7, 8, t_open, t_a, t_n, t_s, _tok(b'": "')],
        ],
        dtype=np.int64,
    )
    scores_2 = np.zeros((2, vocab), dtype=np.float32)
    proc(beam_ids_2, scores_2)
    # Beam 1 should allow `yes` and `no` right after `{"ans": "`!
    assert np.isfinite(scores_2[1, t_yes])
    assert np.isfinite(scores_2[1, t_no])

    # 6. Explicit sequence_ids with interleaved slots & PAD after EOS
    proc.reset()
    s_a = np.zeros((2, vocab), dtype=np.float32)
    proc.process(
        np.array([[1, 2], [1, 2]], dtype=np.int64),
        s_a,
        sequence_ids=["req-A", "req-B"],
    )
    # Swap slot positions in batch with variable-length rows!
    complete_tail = [t_open, t_a, t_n, t_s, _tok(b'": "'), t_yes, _tok(b'", "'), t_n, _tok(b'": '), _tok(b"1"), _tok(b"}"), eos_id]
    proc.process(
        [[1, 2, t_open], [1, 2] + complete_tail],
        np.zeros((2, vocab), dtype=np.float32),
        sequence_ids=["req-B", "req-A"],
    )
    assert proc.get_matcher("req-A").is_finished()
    assert not proc.get_matcher("req-B").is_finished()
    # Padding req-A after EOS does not crash!
    proc.process(
        np.array([[1, 2] + complete_tail + [pad_id]], dtype=np.int64),
        np.zeros((1, vocab), dtype=np.float32),
        sequence_ids=["req-A"],
    )
    assert proc.get_matcher("req-A").is_finished()
    proc.release_sequence("req-A")
    proc.release_sequence("req-B")


# ---------------------------------------------------------------------------
# Qwen2.5-7B-Instruct tests (auto-download if online, clean skip if offline)
# ---------------------------------------------------------------------------


def test_qwen_vocab_decoding_and_special_tokens(
    qwen_hf_tokenizer: Tokenizer, qwen_index: TokenizerIndex
) -> None:
    assert qwen_index.vocab_size >= 151643
    eos_id = qwen_hf_tokenizer.token_to_id("<|im_end|>")
    endoftext_id = qwen_hf_tokenizer.token_to_id("<|endoftext|>")
    assert qwen_index.primary_eos_token_id == eos_id
    assert qwen_index.is_special(eos_id)
    assert qwen_index.is_special(endoftext_id)

    sample_texts = [
        '": "',
        '"},\n  "',
        "true,",
        "hello",
        " 日本語",
        "café",
        "😀",
    ]
    for text in sample_texts:
        ids = qwen_hf_tokenizer.encode(text, add_special_tokens=False).ids
        decoded = qwen_index.decode_bytes(ids)
        assert decoded == text.encode("utf-8"), f"mismatch for {text!r}: {decoded!r}"


def test_zero_copy_numpy_masking_and_batch_api(qwen_index: TokenizerIndex) -> None:
    schema = json.dumps(
        {
            "type": "object",
            "properties": {"ok": {"type": "boolean"}, "n": {"type": "integer"}},
            "required": ["ok", "n"],
        }
    )
    grammar = CompiledGrammar.from_schema(schema, qwen_index, precompute=True)
    assert grammar.num_states > 0
    assert grammar.cached_states_count == grammar.num_states

    matcher = grammar.matcher()
    logits = np.ones(qwen_index.vocab_size + 37, dtype=np.float32)
    orig_ptr = logits.__array_interface__["data"][0]

    matcher.apply_logits_mask(logits)
    assert logits.__array_interface__["data"][0] == orig_ptr
    assert np.all(logits[qwen_index.vocab_size :] == -np.inf)

    eos_id = qwen_index.primary_eos_token_id
    assert eos_id is not None
    assert logits[eos_id] == -np.inf

    u64_buf = np.empty(grammar.bitmask_len, dtype=np.uint64)
    u8_buf = np.empty((qwen_index.vocab_size + 7) // 8, dtype=np.uint8)
    matcher.fill_bitmask(u64_buf)
    matcher.fill_bitmask(u8_buf)
    assert np.array_equal(u64_buf.view(np.uint8)[: len(u8_buf)], u8_buf)

    allowed = _allowed_ids_from_u64_mask(u64_buf, qwen_index.vocab_size)
    assert np.all(logits[allowed] == 1.0)
    mask_bool = np.zeros(qwen_index.vocab_size, dtype=bool)
    mask_bool[allowed] = True
    assert np.all(logits[: qwen_index.vocab_size][~mask_bool] == -np.inf)

    m1 = grammar.matcher()
    m2 = grammar.matcher()
    batch_logits = np.zeros((2, qwen_index.vocab_size), dtype=np.float32)
    apply_batch_logits_mask([m1, m2], batch_logits)
    assert np.array_equal(np.isfinite(batch_logits[0]), mask_bool)
    assert np.array_equal(np.isfinite(batch_logits[1]), mask_bool)


def test_real_bpe_boundary_and_partial_utf8_stress(
    qwen_hf_tokenizer: Tokenizer, qwen_index: TokenizerIndex
) -> None:
    schema = {
        "type": "object",
        "properties": {
            "greeting": {"type": "string"},
            "flag": {"type": "boolean"},
            "nested": {
                "type": "object",
                "properties": {"count": {"type": "integer"}},
                "required": ["count"],
            },
        },
        "required": ["greeting", "flag", "nested"],
    }
    grammar = CompiledGrammar.from_schema(json.dumps(schema), qwen_index)
    matcher = grammar.matcher()

    payload = '{\n  "greeting": "café 日本語 😀",\n  "flag": true,\n  "nested": {"count": 42}\n}'
    token_ids = qwen_hf_tokenizer.encode(payload, add_special_tokens=False).ids
    assert len(token_ids) >= 8

    token_byte_chunks = [qwen_index.token_bytes(tid) for tid in token_ids]
    assert any(
        b in chunk for chunk in token_byte_chunks if chunk for b in [b'":', b",", b"\n"]
    )

    u64_buf = np.empty(grammar.bitmask_len, dtype=np.uint64)
    for tid in token_ids:
        matcher.fill_bitmask(u64_buf)
        word = int(u64_buf[tid >> 6])
        assert (word & (1 << (tid & 63))) != 0, (
            f"token {tid} ({qwen_index.token_bytes(tid)!r}) rejected at state {matcher.current_state}"
        )
        matcher.advance_token(tid)

    assert matcher.is_complete()
    eos_id = qwen_index.primary_eos_token_id
    assert eos_id is not None
    matcher.advance_token(eos_id)
    assert matcher.is_finished()

    matcher.reset()
    prefix_ids = qwen_hf_tokenizer.encode('{"greeting": "', add_special_tokens=False).ids
    matcher.advance_tokens(prefix_ids)
    emoji_bytes = "😀".encode("utf-8")
    byte_to_tid = {}
    for tid in range(qwen_index.vocab_size):
        if not qwen_index.is_special(tid):
            tb = qwen_index.token_bytes(tid)
            if tb is not None and len(tb) == 1:
                byte_to_tid[tb[0]] = tid
    assert len(byte_to_tid) == 256

    matcher.advance_token(byte_to_tid[emoji_bytes[0]])
    matcher.advance_token(byte_to_tid[emoji_bytes[1]])
    matcher.fill_bitmask(u64_buf)
    quote_tid = byte_to_tid[ord('"')]
    assert (int(u64_buf[quote_tid >> 6]) & (1 << (quote_tid & 63))) == 0
    cont_tid = byte_to_tid[emoji_bytes[2]]
    assert (int(u64_buf[cont_tid >> 6]) & (1 << (cont_tid & 63))) != 0

    matcher.advance_token(byte_to_tid[emoji_bytes[2]])
    matcher.advance_token(byte_to_tid[emoji_bytes[3]])
    suffix_ids = qwen_hf_tokenizer.encode(
        '", "flag": false, "nested": {"count": -7}}', add_special_tokens=False
    ).ids
    matcher.advance_tokens(suffix_ids)
    assert matcher.is_complete()


def test_schema_logits_processor_numpy(qwen_index: TokenizerIndex) -> None:
    schema = {
        "type": "object",
        "properties": {"ans": {"enum": ["yes", "no"]}, "score": {"type": "integer"}},
        "required": ["ans", "score"],
    }
    proc = SchemaLogitsProcessor(schema, qwen_index)
    vocab = qwen_index.vocab_size

    input_ids = np.array([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=np.int64)
    scores = np.zeros((2, vocab), dtype=np.float32)
    out = proc(input_ids, scores)
    assert out is scores
    assert np.any(np.isfinite(scores[0]))
    assert np.any(np.isfinite(scores[1]))

    tok0 = int(np.flatnonzero(np.isfinite(scores[0]))[0])
    tok1 = int(np.flatnonzero(np.isfinite(scores[1]))[0])
    input_ids_next = np.concatenate(
        [input_ids, np.array([[tok0], [tok1]], dtype=np.int64)], axis=1
    )
    scores_next = np.zeros((2, vocab), dtype=np.float32)
    proc(input_ids_next, scores_next)
    assert np.any(np.isfinite(scores_next[0]))
    assert np.any(np.isfinite(scores_next[1]))

    proc.reset()
    assert proc.matchers[0].current_state == 0


def test_schema_logits_processor_torch(qwen_index: TokenizerIndex) -> None:
    torch = pytest.importorskip("torch")
    schema = {
        "type": "object",
        "properties": {"ans": {"enum": ["yes", "no"]}, "score": {"type": "integer"}},
        "required": ["ans", "score"],
    }
    proc = SchemaLogitsProcessor(schema, qwen_index)
    vocab = qwen_index.vocab_size

    t_ids = torch.tensor([[1, 2, 3]], dtype=torch.long)
    t_scores = torch.zeros((1, vocab), dtype=torch.float32)
    ptr_before = t_scores.data_ptr()
    proc(t_ids, t_scores)
    assert t_scores.data_ptr() == ptr_before
    assert torch.isfinite(t_scores).any()

    # Auto-reset when new prompt sequence is passed without calling reset()
    t_ids_new = torch.tensor([[9, 10]], dtype=torch.long)
    t_scores_2 = torch.zeros((1, vocab), dtype=torch.float32)
    proc(t_ids_new, t_scores_2)
    assert proc.matchers[0].current_state == 0

    proc.reset()
    t_scores_f16 = torch.zeros((1, vocab), dtype=torch.float16)
    proc(t_ids, t_scores_f16)
    assert torch.isfinite(t_scores_f16).any()


def test_1000_randomized_guided_generations_jsonschema(qwen_index: TokenizerIndex) -> None:
    schemas: list[dict[str, Any]] = [
        {
            "type": "object",
            "properties": {
                "id": {"type": "integer"},
                "kind": {"enum": ["query", "answer", "error"]},
                "ok": {"type": "boolean"},
            },
            "required": ["id", "kind"],
        },
        {
            "type": "object",
            "properties": {
                "tool": {"const": "weather"},
                "params": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string", "maxLength": 10},
                        "days": {"type": "integer"},
                        "units": {"enum": ["metric", "imperial"]},
                    },
                    "required": ["city", "units"],
                },
            },
            "required": ["tool", "params"],
        },
        {
            "type": "object",
            "properties": {
                "scores": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 1,
                    "maxItems": 3,
                },
                "note": {"type": ["string", "null"], "maxLength": 8},
            },
            "required": ["scores", "note"],
        },
        {
            "$defs": {
                "Item": {
                    "type": "object",
                    "properties": {
                        "v": {"type": "integer"},
                        "child": {"anyOf": [{"$ref": "#/$defs/Item"}, {"type": "null"}]},
                    },
                    "required": ["v", "child"],
                }
            },
            "$ref": "#/$defs/Item",
        },
        {
            "type": "object",
            "properties": {
                "a": {"type": "integer"},
                "b": {"type": "boolean"},
                "c": {"type": "null"},
                "d": {"enum": ["x", "y"]},
                "e": {"type": "number"},
                "f": {"type": "string", "maxLength": 6},
                "g": {"type": "integer"},
            },
            "required": ["a", "d", "g"],
        },
        {
            "$defs": {
                "User": {
                    "type": "object",
                    "properties": {
                        "uuid": {"type": "string", "format": "uuid"},
                        "dob": {"type": "string", "format": "date"},
                        "ip": {"type": "string", "format": "ipv4"},
                        "code": {"type": "string", "pattern": "^[A-Z]{2}-[0-9]{3}$"},
                    },
                    "required": ["uuid", "dob", "ip", "code"],
                }
            },
            "allOf": [{"$ref": "#/$defs/User"}],
            "minProperties": 4,
            "maxProperties": 4,
        },
    ]

    rng = np.random.default_rng(20261125)
    fmt_checker = jsonschema.FormatChecker()
    grammars = [
        CompiledGrammar.from_schema(json.dumps(s), qwen_index, max_depth=3)
        for s in schemas
    ]
    validators = [
        jsonschema.Draft202012Validator(s, format_checker=fmt_checker) for s in schemas
    ]

    total_runs = 1000
    for run in range(total_runs):
        idx = run % len(schemas)
        parsed = _guided_random_decode(grammars[idx], qwen_index, rng, max_steps=512)
        validators[idx].validate(parsed)


def test_unbounded_exponents_option(synthetic_index: tuple[TokenizerIndex, int, int]) -> None:
    tok_idx, _, _ = synthetic_index
    schema = json.dumps({"type": "number"})
    g_default = CompiledGrammar.from_schema(schema, tok_idx)
    assert g_default.accepts("1e308")
    assert not g_default.accepts("1e309")
    assert not g_default.accepts("1e999")

    g_unbounded = CompiledGrammar.from_schema(
        schema, tok_idx, allow_unbounded_exponents=True
    )
    assert g_unbounded.accepts("1e308")
    assert g_unbounded.accepts("1e309")
    assert g_unbounded.accepts("1e999")
    assert g_unbounded.accepts("1E-1000")
    assert not g_unbounded.accepts("1e")
    assert not g_unbounded.accepts("1e+")
