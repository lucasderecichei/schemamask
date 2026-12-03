//! WebAssembly (`wasm-bindgen`) bindings for `schemamask-core`.

use std::sync::Arc;

use wasm_bindgen::prelude::*;

use schemamask_core::{
    compile_schema_str, CompileOptions, CompiledGrammar, SchemaMatcher, TokenizerIndex,
};

fn to_js_err(err: impl std::fmt::Display) -> JsValue {
    JsValue::from_str(&err.to_string())
}

/// Pre-indexed tokenizer vocabulary and compressed prefix trie for WebAssembly/WebGPU.
#[wasm_bindgen]
pub struct WasmTokenizerIndex {
    inner: Arc<TokenizerIndex>,
}

#[wasm_bindgen]
impl WasmTokenizerIndex {
    /// Parses a Hugging Face `tokenizer.json` string. Pass `-1` for `eos_token_id` to auto-detect.
    #[wasm_bindgen(js_name = fromJsonStr)]
    pub fn from_json_str(json: &str, eos_token_id: i32) -> Result<WasmTokenizerIndex, JsValue> {
        let eos = (eos_token_id >= 0).then_some(eos_token_id as u32);
        let idx = TokenizerIndex::from_json_str(json, eos).map_err(to_js_err)?;
        Ok(Self {
            inner: Arc::new(idx),
        })
    }

    /// Deserializes a `TokenizerIndex` from `SMTK0001` binary bytes.
    #[wasm_bindgen(js_name = fromBytes)]
    pub fn from_bytes(data: &[u8]) -> Result<WasmTokenizerIndex, JsValue> {
        let idx = TokenizerIndex::from_bytes(data).map_err(to_js_err)?;
        Ok(Self {
            inner: Arc::new(idx),
        })
    }

    /// Serializes this `TokenizerIndex` to `SMTK0001` binary bytes.
    #[wasm_bindgen(js_name = toBytes)]
    pub fn to_bytes(&self) -> Vec<u8> {
        self.inner.to_bytes()
    }

    #[wasm_bindgen(getter, js_name = vocabSize)]
    pub fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }

    #[wasm_bindgen(getter, js_name = bitmaskLen)]
    pub fn bitmask_len(&self) -> usize {
        self.inner.bitmask_len()
    }

    #[wasm_bindgen(getter, js_name = eosTokenIds)]
    pub fn eos_token_ids(&self) -> Vec<u32> {
        self.inner.eos_token_ids().to_vec()
    }

    #[wasm_bindgen(getter, js_name = numTrieNodes)]
    pub fn num_trie_nodes(&self) -> usize {
        self.inner.num_trie_nodes()
    }
}

/// Compiled JSON Schema DFA paired with a `WasmTokenizerIndex`.
#[wasm_bindgen]
pub struct WasmCompiledGrammar {
    inner: Arc<CompiledGrammar>,
}

#[wasm_bindgen]
impl WasmCompiledGrammar {
    /// Compiles a JSON Schema string against `tokenizer`.
    #[wasm_bindgen(js_name = fromSchema)]
    pub fn from_schema(
        schema_json: &str,
        tokenizer: &WasmTokenizerIndex,
        max_depth: usize,
        precompute: bool,
        allow_root_whitespace: bool,
    ) -> Result<WasmCompiledGrammar, JsValue> {
        let options = CompileOptions {
            max_depth,
            allow_root_whitespace,
            ..CompileOptions::default()
        };
        let dfa = compile_schema_str(schema_json, &options).map_err(to_js_err)?;
        let grammar = Arc::new(CompiledGrammar::new(dfa, Arc::clone(&tokenizer.inner)));
        if precompute {
            grammar.precompute_all();
        }
        Ok(Self { inner: grammar })
    }

    /// Deserializes a `CompiledGrammar` from `SMGR0001` binary bytes.
    #[wasm_bindgen(js_name = fromBytes)]
    pub fn from_bytes(
        data: &[u8],
        tokenizer: Option<WasmTokenizerIndex>,
    ) -> Result<WasmCompiledGrammar, JsValue> {
        let tok_arc = tokenizer.map(|t| t.inner);
        let grammar = CompiledGrammar::from_bytes(data, tok_arc).map_err(to_js_err)?;
        Ok(Self {
            inner: Arc::new(grammar),
        })
    }

    /// Serializes this `CompiledGrammar` to `SMGR0001` binary bytes.
    #[wasm_bindgen(js_name = toBytes)]
    pub fn to_bytes(&self, include_tokenizer: bool) -> Vec<u8> {
        self.inner.to_bytes(include_tokenizer)
    }

    #[wasm_bindgen]
    pub fn matcher(&self) -> WasmSchemaMatcher {
        WasmSchemaMatcher {
            inner: self.inner.matcher(),
        }
    }

    #[wasm_bindgen(js_name = precomputeAll)]
    pub fn precompute_all(&self) {
        self.inner.precompute_all();
    }

    #[wasm_bindgen(getter, js_name = numStates)]
    pub fn num_states(&self) -> u32 {
        self.inner.dfa().num_states()
    }

    #[wasm_bindgen(getter, js_name = vocabSize)]
    pub fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }

    #[wasm_bindgen]
    pub fn accepts(&self, text: &str) -> bool {
        self.inner.dfa().accepts_str(text)
    }
}

/// Stateful per-sequence grammar matcher for browser/WebGPU/Node inference loops.
#[wasm_bindgen]
pub struct WasmSchemaMatcher {
    inner: SchemaMatcher,
}

#[wasm_bindgen]
impl WasmSchemaMatcher {
    #[wasm_bindgen(constructor)]
    pub fn new(grammar: &WasmCompiledGrammar) -> WasmSchemaMatcher {
        Self {
            inner: grammar.inner.matcher(),
        }
    }

    #[wasm_bindgen(js_name = cloneMatcher)]
    pub fn clone_matcher(&self) -> WasmSchemaMatcher {
        Self {
            inner: self.inner.clone(),
        }
    }

    #[wasm_bindgen(js_name = advanceToken)]
    pub fn advance_token(&mut self, token_id: u32) -> Result<(), JsValue> {
        self.inner.advance_token(token_id).map_err(to_js_err)
    }

    #[wasm_bindgen(js_name = advanceBytes)]
    pub fn advance_bytes(&mut self, bytes: &[u8]) -> Result<(), JsValue> {
        self.inner.advance_bytes(bytes).map_err(to_js_err)
    }

    /// Writes the packed little-endian bitmask into a `Uint8Array` of length `ceil(vocab_size / 8)`.
    #[wasm_bindgen(js_name = fillBitmaskU8)]
    pub fn fill_bitmask_u8(&self, out: &mut [u8]) -> Result<(), JsValue> {
        let needed = self.inner.grammar().vocab_size().div_ceil(8);
        if out.len() < needed {
            return Err(JsValue::from_str(&format!(
                "Uint8Array too small: got {}, need {needed}",
                out.len()
            )));
        }
        let mask = self.inner.current_bitmask();
        // SAFETY: `[u64]` viewed as little-endian bytes exposes token `tid` at `byte[tid >> 3] & (1 << (tid & 7))`.
        let src_bytes = unsafe {
            std::slice::from_raw_parts(mask.as_ptr() as *const u8, std::mem::size_of_val(mask))
        };
        out[..needed].copy_from_slice(&src_bytes[..needed]);
        if out.len() > needed {
            out[needed..].fill(0);
        }
        Ok(())
    }

    /// Masks disallowed logits in-place to `-Infinity` in a `Float32Array`.
    #[wasm_bindgen(js_name = applyLogitsMask)]
    pub fn apply_logits_mask(&self, logits: &mut [f32]) {
        self.inner.apply_logits_mask(logits);
    }

    #[wasm_bindgen(js_name = jumpForwardBytes)]
    pub fn jump_forward_bytes(
        &mut self,
        skip_optional_whitespace: bool,
        max_bytes: usize,
    ) -> Vec<u8> {
        self.inner
            .jump_forward_bytes(skip_optional_whitespace, max_bytes)
    }

    #[wasm_bindgen(js_name = jumpForwardTokens)]
    pub fn jump_forward_tokens(
        &mut self,
        skip_optional_whitespace: bool,
        max_bytes: usize,
    ) -> Vec<u32> {
        self.inner
            .jump_forward_tokens(skip_optional_whitespace, max_bytes)
    }

    #[wasm_bindgen(js_name = isComplete)]
    pub fn is_complete(&self) -> bool {
        self.inner.is_complete()
    }

    #[wasm_bindgen(js_name = isFinished)]
    pub fn is_finished(&self) -> bool {
        self.inner.is_finished()
    }

    #[wasm_bindgen(getter, js_name = currentState)]
    pub fn current_state(&self) -> u32 {
        self.inner.current_state()
    }

    #[wasm_bindgen]
    pub fn reset(&mut self) {
        self.inner.reset();
    }
}
