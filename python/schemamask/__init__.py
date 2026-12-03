"""High-performance CPU-bound grammar-constrained decoding engine."""

from schemamask._schemamask import (
    CompiledGrammar,
    SchemaMatcher,
    TokenizerIndex,
    apply_batch_logits_mask,
    core_version,
)
from schemamask.logits_processor import SchemaLogitsProcessor, extract_json_schema

__version__ = "0.1.0"

__all__ = [
    "CompiledGrammar",
    "SchemaLogitsProcessor",
    "SchemaMatcher",
    "TokenizerIndex",
    "apply_batch_logits_mask",
    "core_version",
    "extract_json_schema",
]
