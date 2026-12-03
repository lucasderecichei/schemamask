//! Error types for `schemamask-core`.

use thiserror::Error;

/// Errors returned while parsing or compiling a JSON Schema into a DFA.
#[derive(Debug, Error)]
pub enum SchemaError {
    /// Failed to parse the JSON Schema document.
    #[error("invalid JSON in schema: {0}")]
    InvalidJson(#[from] serde_json::Error),

    /// Unsupported or malformed JSON Schema construct.
    #[error("invalid schema: {0}")]
    InvalidSchema(String),

    /// A `$ref` pointer could not be resolved.
    #[error("unresolved $ref `{0}`")]
    UnresolvedRef(String),

    /// Schema compilation yields an empty language (no valid JSON instance exists).
    #[error("unsatisfiable schema: {0}")]
    Unsatisfiable(String),

    /// Compilation exceeded a configured state limit.
    #[error("DFA state budget exceeded (limit: {limit})")]
    StateBudgetExceeded {
        /// Maximum number of DFA states allowed.
        limit: usize,
    },

    /// I/O failure while saving or loading serialized grammar data.
    #[error("grammar I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// Deserializing tokenizer metadata embedded in a compiled grammar failed.
    #[error("tokenizer error: {0}")]
    Tokenizer(#[from] TokenizerError),
}

/// Errors returned while loading or indexing a tokenizer vocabulary.
#[derive(Debug, Error)]
pub enum TokenizerError {
    /// Failed to read a tokenizer file from disk.
    #[error("failed to read tokenizer file: {0}")]
    Io(#[from] std::io::Error),

    /// Failed to parse `tokenizer.json`.
    #[error("invalid tokenizer JSON: {0}")]
    InvalidJson(#[from] serde_json::Error),

    /// Missing or malformed fields in `tokenizer.json`.
    #[error("invalid tokenizer format: {0}")]
    InvalidFormat(String),
}

/// Errors returned while advancing a [`crate::SchemaMatcher`] with a token ID.
#[derive(Debug, Error)]
pub enum MatchError {
    /// The token ID is out of bounds for the vocabulary.
    #[error("token id {token_id} out of bounds (vocab_size={vocab_size})")]
    UnknownToken {
        /// Supplied token ID.
        token_id: u32,
        /// Vocabulary size of the tokenizer.
        vocab_size: usize,
    },

    /// The token is disallowed in the current grammar state.
    #[error("token id {token_id} is invalid in current DFA state {state}")]
    InvalidToken {
        /// Supplied token ID.
        token_id: u32,
        /// Current DFA state ID.
        state: u32,
    },

    /// A token was supplied after EOS already terminated generation.
    #[error("matcher already finished on EOS (received token id {token_id})")]
    AlreadyFinished {
        /// Supplied token ID.
        token_id: u32,
    },
}
