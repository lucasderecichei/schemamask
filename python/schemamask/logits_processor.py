"""Drop-in Hugging Face compatible LogitsProcessor for JSON Schema decoding."""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from typing import Any, Optional, Union

import numpy as np

from schemamask._schemamask import (
    CompiledGrammar,
    SchemaMatcher,
    TokenizerIndex,
    apply_batch_logits_mask,
)

try:
    from transformers import LogitsProcessor as _HFLogitsProcessorBase
except ImportError:
    _HFLogitsProcessorBase = object  # type: ignore[misc, assignment]

_BIT_LUT_NP = np.unpackbits(
    np.arange(256, dtype=np.uint8)[:, None], axis=1, bitorder="little"
).astype(bool)


def extract_json_schema(schema_or_model: Any, *, mode: str = "validation") -> Union[dict[str, Any], str]:
    """Extracts a raw JSON Schema from a dict, JSON string, OpenAI `response_format`, or Pydantic model."""
    if isinstance(schema_or_model, str):
        return schema_or_model
    if isinstance(schema_or_model, dict):
        # OpenAI response_format: {"type": "json_schema", "json_schema": {"name": ..., "schema": {...}}}
        if (
            schema_or_model.get("type") == "json_schema"
            and isinstance(schema_or_model.get("json_schema"), dict)
            and "schema" in schema_or_model["json_schema"]
        ):
            return schema_or_model["json_schema"]["schema"]
        # OpenAI inner json_schema payload: {"name": ..., "strict": True, "schema": {...}}
        if (
            "schema" in schema_or_model
            and isinstance(schema_or_model["schema"], dict)
            and "type" not in schema_or_model
            and "properties" not in schema_or_model
            and "$defs" not in schema_or_model
            and "allOf" not in schema_or_model
            and "anyOf" not in schema_or_model
            and "oneOf" not in schema_or_model
        ):
            return schema_or_model["schema"]
        return schema_or_model

    # Pydantic v2 BaseModel class or instance
    if hasattr(schema_or_model, "model_json_schema") and callable(schema_or_model.model_json_schema):
        if mode == "validation":
            return schema_or_model.model_json_schema()
        return schema_or_model.model_json_schema(mode=mode)

    # Pydantic v1 fallback
    if hasattr(schema_or_model, "schema") and callable(schema_or_model.schema):
        return schema_or_model.schema()

    # Pydantic v2 TypeAdapter fallback (supports TypedDict, dataclasses, list[T], Union[...], etc.)
    try:
        from pydantic import TypeAdapter

        return TypeAdapter(schema_or_model).json_schema(mode=mode)  # type: ignore[arg-type]
    except ImportError as exc:
        raise TypeError(
            "schema must be a JSON Schema dict/str, OpenAI response_format dict, "
            "or a Pydantic v2 BaseModel/type (install `pydantic>=2.0` for TypeAdapter support)"
        ) from exc


def _coerce_tokenizer_index(
    tokenizer: Any, eos_token_id: Optional[int] = None
) -> TokenizerIndex:
    if isinstance(tokenizer, TokenizerIndex):
        return tokenizer
    if isinstance(tokenizer, (str, os.PathLike)):
        return TokenizerIndex.from_file(os.fspath(tokenizer), eos_token_id=eos_token_id)
    # Hugging Face PreTrainedTokenizerFast
    if hasattr(tokenizer, "backend_tokenizer"):
        eos = eos_token_id if eos_token_id is not None else getattr(tokenizer, "eos_token_id", None)
        return TokenizerIndex.from_json_str(
            tokenizer.backend_tokenizer.to_str(), eos_token_id=eos
        )
    # tokenizers.Tokenizer
    if hasattr(tokenizer, "to_str"):
        return TokenizerIndex.from_json_str(tokenizer.to_str(), eos_token_id=eos_token_id)
    raise TypeError(
        "tokenizer must be a TokenizerIndex, path to tokenizer.json, "
        "tokenizers.Tokenizer, or Hugging Face PreTrainedTokenizerFast"
    )


def _infer_pad_token_id(tokenizer: Any, explicit: Optional[int]) -> Optional[int]:
    if explicit is not None:
        return explicit
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if isinstance(pad_id, int):
        return pad_id
    return None


class SchemaLogitsProcessor(_HFLogitsProcessorBase):  # type: ignore[misc]
    """Drop-in Hugging Face `LogitsProcessor` enforcing a JSON Schema grammar.

    Supports NumPy `float32` arrays, PyTorch CPU/GPU tensors, Pydantic v2 models,
    OpenAI `response_format` dicts, and jump-forward deterministic span emission.

    Sequence & Batch / Beam Handling:
        - Automatically tracks full prompt/generation prefixes across `__call__` invocations:
          starting a new prompt (shorter, equal-length, or differing prefix) automatically
          resets the corresponding matcher without requiring manual `.reset()`.
        - Automatically handles Hugging Face beam search (`num_beams > 1`) parent reordering
          by cloning the matching parent beam's `SchemaMatcher` when prefixes re-order.
        - **Caveats**: If two consecutive standalone requests happen to share an identical
          finished sequence as a strict prefix, or if using continuous batching where slot
          ownership shifts arbitrarily, call `.reset()` between requests or use
          `.process(input_ids, scores, sequence_ids=...)` with explicit request IDs.
    """

    def __init__(
        self,
        schema_or_grammar: Union[CompiledGrammar, dict[str, Any], str, Any],
        tokenizer: Any = None,
        *,
        eos_token_id: Optional[int] = None,
        pad_token_id: Optional[int] = None,
        max_depth: int = 8,
        precompute: bool = False,
        allow_root_whitespace: bool = True,
        allow_unbounded_exponents: bool = False,
    ) -> None:
        if isinstance(schema_or_grammar, CompiledGrammar):
            self.grammar = schema_or_grammar
        else:
            if tokenizer is None:
                raise ValueError("tokenizer is required when passing a raw JSON Schema or model")
            tok_index = _coerce_tokenizer_index(tokenizer, eos_token_id=eos_token_id)
            raw_schema = extract_json_schema(schema_or_grammar)
            schema_json = (
                raw_schema if isinstance(raw_schema, str) else json.dumps(raw_schema)
            )
            self.grammar = CompiledGrammar.from_schema(
                schema_json,
                tok_index,
                max_depth=max_depth,
                precompute=precompute,
                allow_root_whitespace=allow_root_whitespace,
                allow_unbounded_exponents=allow_unbounded_exponents,
            )

        self._pad_token_id: Optional[int] = _infer_pad_token_id(tokenizer, pad_token_id)
        self._eos_token_ids: set[int] = set(self.grammar.eos_token_ids)
        self._matchers: list[SchemaMatcher] = []
        self._prev_np: Optional[np.ndarray] = None
        self._prev_tensor: Any = None
        self._prev_rows: Optional[list[tuple[int, ...]]] = None
        self._seq_states: dict[Any, tuple[SchemaMatcher, Optional[tuple[int, ...]]]] = {}
        self._bit_bytes_len = (self.grammar.vocab_size + 7) // 8
        self._u8_buf: Optional[np.ndarray] = None
        self._torch_luts: dict[Any, Any] = {}

    @classmethod
    def from_pydantic(
        cls,
        model: Any,
        tokenizer: Any,
        *,
        eos_token_id: Optional[int] = None,
        pad_token_id: Optional[int] = None,
        max_depth: int = 8,
        precompute: bool = False,
        allow_root_whitespace: bool = True,
        allow_unbounded_exponents: bool = False,
        mode: str = "validation",
    ) -> SchemaLogitsProcessor:
        """Constructs a `SchemaLogitsProcessor` directly from a Pydantic v2 model or type."""
        schema = extract_json_schema(model, mode=mode)
        return cls(
            schema,
            tokenizer,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            max_depth=max_depth,
            precompute=precompute,
            allow_root_whitespace=allow_root_whitespace,
            allow_unbounded_exponents=allow_unbounded_exponents,
        )

    @classmethod
    def from_openai(
        cls,
        response_format: dict[str, Any],
        tokenizer: Any,
        *,
        eos_token_id: Optional[int] = None,
        pad_token_id: Optional[int] = None,
        max_depth: int = 8,
        precompute: bool = False,
        allow_root_whitespace: bool = True,
        allow_unbounded_exponents: bool = False,
    ) -> SchemaLogitsProcessor:
        """Constructs a `SchemaLogitsProcessor` from an OpenAI `response_format` dictionary."""
        schema = extract_json_schema(response_format)
        return cls(
            schema,
            tokenizer,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            max_depth=max_depth,
            precompute=precompute,
            allow_root_whitespace=allow_root_whitespace,
            allow_unbounded_exponents=allow_unbounded_exponents,
        )

    @classmethod
    def from_grammar_file(
        cls,
        path: Union[str, os.PathLike[str]],
        tokenizer: Any = None,
        *,
        eos_token_id: Optional[int] = None,
        pad_token_id: Optional[int] = None,
    ) -> SchemaLogitsProcessor:
        """Loads a precompiled `SMGR0001` grammar file from disk."""
        tok_idx = (
            _coerce_tokenizer_index(tokenizer, eos_token_id=eos_token_id)
            if tokenizer is not None
            else None
        )
        grammar = CompiledGrammar.load(os.fspath(path), tok_idx)
        return cls(grammar, tokenizer, eos_token_id=eos_token_id, pad_token_id=pad_token_id)

    def reset(self, sequence_id: Any = None) -> None:
        """Resets internal matcher state (or a single explicit `sequence_id`)."""
        if sequence_id is not None:
            if sequence_id in self._seq_states:
                matcher, _ = self._seq_states[sequence_id]
                matcher.reset()
                self._seq_states[sequence_id] = (matcher, None)
            return

        for m in self._matchers:
            m.reset()
        self._prev_np = None
        self._prev_tensor = None
        self._prev_rows = None
        self._seq_states.clear()

    def release_sequence(self, sequence_id: Any) -> None:
        """Frees tracking state for a finished explicit `sequence_id`."""
        self._seq_states.pop(sequence_id, None)

    def get_matcher(self, sequence_id: Any = 0) -> SchemaMatcher:
        """Returns the `SchemaMatcher` for an explicit `sequence_id` (creating it if absent)."""
        if sequence_id in self._seq_states:
            return self._seq_states[sequence_id][0]
        if isinstance(sequence_id, int) and 0 <= sequence_id < len(self._matchers):
            return self._matchers[sequence_id]
        matcher = self.grammar.matcher()
        self._seq_states[sequence_id] = (matcher, None)
        return matcher

    @property
    def matchers(self) -> list[SchemaMatcher]:
        """Returns the per-batch-row `SchemaMatcher` instances."""
        return self._matchers

    def jump_forward_bytes(
        self,
        row: int = 0,
        *,
        skip_optional_whitespace: bool = True,
        max_bytes: int = 4096,
    ) -> bytes:
        """Advances batch row `row` through deterministic forced bytes and returns them."""
        if not self._matchers:
            self._matchers = [self.grammar.matcher()]
        return self._matchers[row].jump_forward_bytes(skip_optional_whitespace, max_bytes)

    def jump_forward_tokens(
        self,
        row: int = 0,
        *,
        skip_optional_whitespace: bool = True,
        max_bytes: int = 4096,
    ) -> list[int]:
        """Advances batch row `row` through deterministic forced tokens and returns their IDs."""
        if not self._matchers:
            self._matchers = [self.grammar.matcher()]
        return self._matchers[row].jump_forward_tokens(skip_optional_whitespace, max_bytes)

    def _advance_matcher_tail(self, matcher: SchemaMatcher, tail_ids: Sequence[int]) -> bool:
        """Advances `matcher` over `tail_ids`; returns `False` if a new non-PAD sequence extended past EOS."""
        for tok_id in tail_ids:
            tid = int(tok_id)
            if matcher.is_finished():
                if self._pad_token_id is not None and tid == self._pad_token_id:
                    continue
                if self._is_eos(tid):
                    continue
                return False
            matcher.advance_token(tid)
        return True

    def _is_eos(self, token_id: int) -> bool:
        return token_id in self._eos_token_ids

    def _extract_rows_2d(self, input_ids: Any) -> list[tuple[int, ...]]:
        if isinstance(input_ids, np.ndarray):
            arr = input_ids[None, :] if input_ids.ndim == 1 else input_ids
            return [tuple(int(x) for x in row) for row in arr.tolist()]
        if hasattr(input_ids, "detach"):
            t = input_ids.unsqueeze(0) if input_ids.ndim == 1 else input_ids
            return [tuple(int(x) for x in row) for row in t.detach().cpu().tolist()]
        if isinstance(input_ids, (list, tuple)):
            if input_ids and not isinstance(input_ids[0], (list, tuple)):
                return [tuple(int(x) for x in input_ids)]
            return [tuple(int(x) for x in row) for row in input_ids]
        return [tuple(int(x) for x in row) for row in input_ids]

    def _advance_explicit_sequences(
        self, input_ids: Any, batch_size: int, sequence_ids: Sequence[Any]
    ) -> list[SchemaMatcher]:
        if len(sequence_ids) != batch_size:
            raise ValueError(
                f"sequence_ids length ({len(sequence_ids)}) must match batch_size ({batch_size})"
            )
        rows = self._extract_rows_2d(input_ids) if input_ids is not None else [() for _ in range(batch_size)]
        active: list[SchemaMatcher] = []
        for row_tokens, seq_id in zip(rows, sequence_ids):
            entry = self._seq_states.get(seq_id)
            if entry is None:
                m = self.grammar.matcher()
                self._seq_states[seq_id] = (m, row_tokens if input_ids is not None else None)
                active.append(m)
                continue
            matcher, prev_tokens = entry
            if input_ids is None or prev_tokens is None:
                self._seq_states[seq_id] = (matcher, row_tokens if input_ids is not None else None)
                active.append(matcher)
                continue
            prev_len = len(prev_tokens)
            if len(row_tokens) >= prev_len and row_tokens[:prev_len] == prev_tokens:
                if len(row_tokens) > prev_len:
                    if not self._advance_matcher_tail(matcher, row_tokens[prev_len:]):
                        matcher = self.grammar.matcher()
            else:
                # Sequence ID was reused with a fresh prompt prefix -> reset cleanly.
                matcher.reset()
            self._seq_states[seq_id] = (matcher, row_tokens)
            active.append(matcher)
        self._matchers = active
        return active

    def _advance_from_input_ids(self, input_ids: Any, batch_size: int) -> None:
        if input_ids is None:
            if len(self._matchers) != batch_size:
                self._matchers = [self.grammar.matcher() for _ in range(batch_size)]
            return

        # Fast path 1: contiguous/in-memory NumPy arrays
        if isinstance(input_ids, np.ndarray):
            cur_2d = input_ids[None, :] if input_ids.ndim == 1 else input_ids
            if cur_2d.shape[0] != batch_size:
                raise ValueError(
                    f"input_ids batch ({cur_2d.shape[0]}) does not match scores batch ({batch_size})"
                )
            seq_len = cur_2d.shape[1]
            if (
                self._prev_np is not None
                and self._prev_np.shape[0] == batch_size
                and len(self._matchers) == batch_size
            ):
                prev_len = self._prev_np.shape[1]
                if seq_len == prev_len and np.array_equal(cur_2d, self._prev_np):
                    return
                if seq_len > prev_len and np.array_equal(cur_2d[:, :prev_len], self._prev_np):
                    ok_all = True
                    if seq_len == prev_len + 1:
                        for row_idx in range(batch_size):
                            if not self._advance_matcher_tail(
                                self._matchers[row_idx], (int(cur_2d[row_idx, prev_len]),)
                            ):
                                ok_all = False
                                break
                    else:
                        for row_idx in range(batch_size):
                            if not self._advance_matcher_tail(
                                self._matchers[row_idx], cur_2d[row_idx, prev_len:].tolist()
                            ):
                                ok_all = False
                                break
                    if ok_all:
                        self._prev_np = cur_2d.copy()
                        self._prev_rows = None
                        self._prev_tensor = None
                        return

        # Fast path 2: PyTorch tensors (CPU or CUDA)
        if hasattr(input_ids, "detach"):
            import torch

            cur_t = input_ids.unsqueeze(0) if input_ids.ndim == 1 else input_ids
            if cur_t.shape[0] != batch_size:
                raise ValueError(
                    f"input_ids batch ({cur_t.shape[0]}) does not match scores batch ({batch_size})"
                )
            seq_len = cur_t.shape[1]
            if (
                self._prev_tensor is not None
                and self._prev_tensor.device == cur_t.device
                and self._prev_tensor.shape[0] == batch_size
                and len(self._matchers) == batch_size
            ):
                prev_len = self._prev_tensor.shape[1]
                if seq_len == prev_len and torch.equal(cur_t, self._prev_tensor):
                    return
                if seq_len > prev_len and torch.equal(cur_t[:, :prev_len], self._prev_tensor):
                    tail_rows = cur_t[:, prev_len:].detach().cpu().tolist()
                    ok_all = True
                    for row_idx, tail in enumerate(tail_rows):
                        if not self._advance_matcher_tail(self._matchers[row_idx], tail):
                            ok_all = False
                            break
                    if ok_all:
                        self._prev_tensor = cur_t.detach().clone()
                        self._prev_np = None
                        self._prev_rows = None
                        return

        # General path: handles new prompts (any length), batch size changes, and beam reordering.
        cur_rows = self._extract_rows_2d(input_ids)
        if len(cur_rows) != batch_size:
            raise ValueError(
                f"input_ids batch ({len(cur_rows)}) does not match scores batch ({batch_size})"
            )

        prev_rows = self._prev_rows
        if prev_rows is None:
            if self._prev_np is not None:
                prev_rows = [tuple(int(x) for x in r) for r in self._prev_np.tolist()]
            elif self._prev_tensor is not None:
                prev_rows = [
                    tuple(int(x) for x in r) for r in self._prev_tensor.detach().cpu().tolist()
                ]
            else:
                prev_rows = []

        prev_matchers = self._matchers
        new_matchers: list[SchemaMatcher] = []

        for row_idx, cur_row in enumerate(cur_rows):
            matched_matcher: Optional[SchemaMatcher] = None
            cur_len = len(cur_row)

            # Prefer same batch slot first, then scan all prior rows (beam search reorder).
            candidate_order = (
                [row_idx] + [k for k in range(len(prev_rows)) if k != row_idx]
                if row_idx < len(prev_rows)
                else list(range(len(prev_rows)))
            )
            for k in candidate_order:
                if k >= len(prev_matchers):
                    continue
                p_row = prev_rows[k]
                p_len = len(p_row)
                if cur_len >= p_len and cur_row[:p_len] == p_row:
                    candidate = prev_matchers[k].clone()
                    if cur_len > p_len:
                        if not self._advance_matcher_tail(candidate, cur_row[p_len:]):
                            continue
                    matched_matcher = candidate
                    break

            new_matchers.append(
                matched_matcher if matched_matcher is not None else self.grammar.matcher()
            )

        self._matchers = new_matchers
        self._prev_rows = cur_rows
        if isinstance(input_ids, np.ndarray):
            self._prev_np = (input_ids[None, :] if input_ids.ndim == 1 else input_ids).copy()
            self._prev_tensor = None
        elif hasattr(input_ids, "detach"):
            cur_t = input_ids.unsqueeze(0) if input_ids.ndim == 1 else input_ids
            self._prev_tensor = cur_t.detach().clone()
            self._prev_np = None
        else:
            self._prev_np = None
            self._prev_tensor = None

    def _mask_numpy(self, scores: np.ndarray, matchers: list[SchemaMatcher]) -> np.ndarray:
        if scores.dtype != np.float32 or not scores.flags["C_CONTIGUOUS"]:
            raise ValueError("NumPy scores must be C-contiguous float32")
        if scores.ndim == 1:
            matchers[0].apply_logits_mask(scores)
        elif scores.ndim == 2:
            apply_batch_logits_mask(matchers, scores)
        else:
            raise ValueError(f"expected 1D or 2D scores, got {scores.ndim}D")
        return scores

    def _mask_torch(self, scores: Any, matchers: list[SchemaMatcher]) -> Any:
        import torch

        if scores.device.type == "cpu" and scores.dtype == torch.float32 and scores.is_contiguous():
            arr = scores.detach().numpy()
            if arr.ndim == 1:
                matchers[0].apply_logits_mask(arr)
            elif arr.ndim == 2:
                apply_batch_logits_mask(matchers, arr)
            else:
                raise ValueError(f"expected 1D or 2D scores, got {arr.ndim}D")
            return scores

        # GPU or non-float32 tensor: write compact uint8 bitmask in Rust (zero allocations),
        # transfer ~vocab/8 bytes to target device, and unpack via cached [256, 8] LUT.
        batch_size = 1 if scores.ndim == 1 else scores.shape[0]
        if self._u8_buf is None or self._u8_buf.shape != (batch_size, self._bit_bytes_len):
            self._u8_buf = np.empty((batch_size, self._bit_bytes_len), dtype=np.uint8)

        for row_idx, m in enumerate(matchers):
            m.fill_bitmask(self._u8_buf[row_idx])

        device = scores.device
        lut = self._torch_luts.get(device)
        if lut is None:
            lut = torch.from_numpy(_BIT_LUT_NP).to(device=device)
            self._torch_luts[device] = lut

        bit_tensor = torch.from_numpy(self._u8_buf).to(device=device, non_blocking=True)
        vocab_size = self.grammar.vocab_size
        allowed = lut[bit_tensor.to(torch.long)].reshape(batch_size, -1)[:, :vocab_size]

        score_vocab = scores.shape[-1]
        if score_vocab > vocab_size:
            pad = torch.zeros(
                (batch_size, score_vocab - vocab_size),
                dtype=torch.bool,
                device=device,
            )
            allowed = torch.cat([allowed, pad], dim=1)
        elif score_vocab < vocab_size:
            allowed = allowed[:, :score_vocab]

        if scores.ndim == 1:
            allowed = allowed.squeeze(0)
        scores.masked_fill_(~allowed, float("-inf"))
        return scores

    def process(
        self,
        input_ids: Any,
        scores: Any,
        *,
        sequence_ids: Optional[Sequence[Any]] = None,
    ) -> Any:
        """Applies grammar masking with optional explicit per-row `sequence_ids`."""
        ndim = scores.ndim
        batch_size = 1 if ndim == 1 else scores.shape[0]
        if sequence_ids is not None:
            active = self._advance_explicit_sequences(input_ids, batch_size, sequence_ids)
        else:
            self._advance_from_input_ids(input_ids, batch_size)
            active = self._matchers

        if isinstance(scores, np.ndarray):
            return self._mask_numpy(scores, active)
        return self._mask_torch(scores, active)

    def __call__(self, input_ids: Any, scores: Any) -> Any:
        return self.process(input_ids, scores)
