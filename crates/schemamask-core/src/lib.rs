//! Core grammar-constrained decoding engine for `schemamask`.
//!
//! Compiles JSON Schema definitions into minimised byte-level DFAs over UTF-8
//! bytes (`0..=255`) with strict RFC 8259 syntax enforcement, builds compressed
//! vocabulary prefix tries from Hugging Face `tokenizer.json`, and masks token
//! logits in microseconds with zero heap allocations on the hot path.

pub mod byteset;
pub mod dfa;
pub mod error;
pub mod grammar;
mod nfa;
mod regex_nfa;
pub mod sampler;
mod schema;
pub mod tokenizer;

use serde_json::Value;

pub use dfa::{Dfa, DEAD_STATE};
pub use error::{MatchError, SchemaError, TokenizerError};
pub use grammar::{CompiledGrammar, SchemaMatcher};
pub use sampler::LogitsConstraint;
pub use schema::CompileOptions;
pub use tokenizer::{decode_gpt2_byte_level, TokenizerIndex};

/// Compiles a parsed `serde_json::Value` JSON Schema into a minimised byte-level [`Dfa`].
pub fn compile_schema(schema: &Value, options: &CompileOptions) -> Result<Dfa, SchemaError> {
    let ir = schema::parse_schema(schema, options)?;
    let nfa = nfa::build_nfa(&ir, options)?;
    dfa::compile_nfa_to_dfa(&nfa, options)
}

/// Parses a JSON Schema string and compiles it into a minimised byte-level [`Dfa`].
pub fn compile_schema_str(schema_json: &str, options: &CompileOptions) -> Result<Dfa, SchemaError> {
    let val: Value = serde_json::from_str(schema_json)?;
    compile_schema(&val, options)
}

/// Returns the crate version.
pub const fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}
