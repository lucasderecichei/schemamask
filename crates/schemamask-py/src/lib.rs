//! PyO3 Python bindings for `schemamask-core` with zero-copy buffer masking.

use std::sync::Arc;

use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;

use schemamask_core::{
    compile_schema_str, CompileOptions, CompiledGrammar as CoreCompiledGrammar,
    SchemaMatcher as CoreSchemaMatcher, TokenizerIndex as CoreTokenizerIndex,
};

/// Pre-indexed vocabulary and compressed byte-level prefix trie.
#[pyclass(name = "TokenizerIndex", module = "schemamask._schemamask", frozen)]
pub struct PyTokenizerIndex {
    inner: Arc<CoreTokenizerIndex>,
}

#[pymethods]
impl PyTokenizerIndex {
    /// Loads a Hugging Face `tokenizer.json` file.
    #[staticmethod]
    #[pyo3(signature = (path, eos_token_id=None))]
    fn from_file(path: &str, eos_token_id: Option<u32>) -> PyResult<Self> {
        let idx = CoreTokenizerIndex::from_file(path, eos_token_id)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Self {
            inner: Arc::new(idx),
        })
    }

    /// Parses a Hugging Face `tokenizer.json` JSON string.
    #[staticmethod]
    #[pyo3(signature = (json, eos_token_id=None))]
    fn from_json_str(json: &str, eos_token_id: Option<u32>) -> PyResult<Self> {
        let idx = CoreTokenizerIndex::from_json_str(json, eos_token_id)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Self {
            inner: Arc::new(idx),
        })
    }

    /// Constructs a `TokenizerIndex` from explicit token byte strings.
    #[staticmethod]
    #[pyo3(signature = (tokens, eos_token_ids, special_token_ids=None))]
    fn from_vocab(
        tokens: Vec<Vec<u8>>,
        eos_token_ids: Vec<u32>,
        special_token_ids: Option<Vec<u32>>,
    ) -> PyResult<Self> {
        let special = special_token_ids.unwrap_or_default();
        let idx = CoreTokenizerIndex::from_vocab(tokens, eos_token_ids, &special)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Self {
            inner: Arc::new(idx),
        })
    }

    #[getter]
    fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }

    #[getter]
    fn bitmask_len(&self) -> usize {
        self.inner.bitmask_len()
    }

    #[getter]
    fn eos_token_ids(&self) -> Vec<u32> {
        self.inner.eos_token_ids().to_vec()
    }

    #[getter]
    fn primary_eos_token_id(&self) -> Option<u32> {
        self.inner.primary_eos_token_id()
    }

    #[getter]
    fn num_trie_nodes(&self) -> usize {
        self.inner.num_trie_nodes()
    }

    fn token_bytes(&self, token_id: u32) -> Option<Vec<u8>> {
        self.inner.token_bytes(token_id).map(|b| b.to_vec())
    }

    fn is_special(&self, token_id: u32) -> bool {
        self.inner.is_special(token_id)
    }

    fn decode_bytes(&self, token_ids: Vec<u32>) -> Vec<u8> {
        self.inner.decode_bytes(&token_ids)
    }

    /// Serializes this `TokenizerIndex` to compact binary `SMTK0001` bytes.
    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        let bytes = self.inner.to_bytes();
        PyBytes::new(py, &bytes)
    }

    /// Deserializes a `TokenizerIndex` from binary `SMTK0001` bytes.
    #[staticmethod]
    fn from_bytes(data: &[u8]) -> PyResult<Self> {
        let idx = CoreTokenizerIndex::from_bytes(data)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Self {
            inner: Arc::new(idx),
        })
    }

    /// Saves this `TokenizerIndex` to disk (`SMTK0001`).
    fn save(&self, path: &str) -> PyResult<()> {
        self.inner
            .save(path)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// Loads a `TokenizerIndex` previously saved with `save()`.
    #[staticmethod]
    fn load(path: &str) -> PyResult<Self> {
        let idx =
            CoreTokenizerIndex::load(path).map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Self {
            inner: Arc::new(idx),
        })
    }

    #[getter]
    fn fingerprint(&self) -> u64 {
        self.inner.fingerprint()
    }
}

/// Minimised DFA combined with a `TokenizerIndex` and thread-safe bitmask cache.
#[pyclass(name = "CompiledGrammar", module = "schemamask._schemamask", frozen)]
pub struct PyCompiledGrammar {
    inner: Arc<CoreCompiledGrammar>,
}

#[pymethods]
impl PyCompiledGrammar {
    /// Compiles a JSON Schema string against `tokenizer` into a `CompiledGrammar`.
    #[staticmethod]
    #[pyo3(signature = (schema_json, tokenizer, max_depth=8, precompute=false, allow_root_whitespace=true, allow_unbounded_exponents=false))]
    fn from_schema(
        schema_json: &str,
        tokenizer: &PyTokenizerIndex,
        max_depth: usize,
        precompute: bool,
        allow_root_whitespace: bool,
        allow_unbounded_exponents: bool,
    ) -> PyResult<Self> {
        let options = CompileOptions {
            max_depth,
            allow_root_whitespace,
            allow_unbounded_exponents,
            ..CompileOptions::default()
        };
        let dfa = compile_schema_str(schema_json, &options)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let grammar = Arc::new(CoreCompiledGrammar::new(dfa, Arc::clone(&tokenizer.inner)));
        if precompute {
            grammar.precompute_all();
        }
        Ok(Self { inner: grammar })
    }

    fn matcher(&self) -> PySchemaMatcher {
        PySchemaMatcher {
            inner: CoreSchemaMatcher::new(Arc::clone(&self.inner)),
        }
    }

    fn precompute_all(&self) {
        self.inner.precompute_all();
    }

    #[getter]
    fn num_states(&self) -> u32 {
        self.inner.dfa().num_states()
    }

    #[getter]
    fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }

    #[getter]
    fn bitmask_len(&self) -> usize {
        self.inner.bitmask_len()
    }

    #[getter]
    fn cached_states_count(&self) -> usize {
        self.inner.cached_states_count()
    }

    #[getter]
    fn eos_token_ids(&self) -> Vec<u32> {
        self.inner.tokenizer().eos_token_ids().to_vec()
    }

    fn accepts(&self, text: &str) -> bool {
        self.inner.dfa().accepts_str(text)
    }

    /// Serializes this `CompiledGrammar` to binary `SMGR0001` bytes.
    #[pyo3(signature = (include_tokenizer=true))]
    fn to_bytes<'py>(&self, py: Python<'py>, include_tokenizer: bool) -> Bound<'py, PyBytes> {
        let bytes = self.inner.to_bytes(include_tokenizer);
        PyBytes::new(py, &bytes)
    }

    /// Deserializes a `CompiledGrammar` from binary `SMGR0001` bytes.
    #[staticmethod]
    #[pyo3(signature = (data, tokenizer=None))]
    fn from_bytes(data: &[u8], tokenizer: Option<&PyTokenizerIndex>) -> PyResult<Self> {
        let tok_arc = tokenizer.map(|t| Arc::clone(&t.inner));
        let grammar = CoreCompiledGrammar::from_bytes(data, tok_arc)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Self {
            inner: Arc::new(grammar),
        })
    }

    /// Saves this `CompiledGrammar` to disk (`SMGR0001`).
    #[pyo3(signature = (path, include_tokenizer=true))]
    fn save(&self, path: &str, include_tokenizer: bool) -> PyResult<()> {
        self.inner
            .save(path, include_tokenizer)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// Loads a `CompiledGrammar` from disk (`SMGR0001`).
    #[staticmethod]
    #[pyo3(signature = (path, tokenizer=None))]
    fn load(path: &str, tokenizer: Option<&PyTokenizerIndex>) -> PyResult<Self> {
        let tok_arc = tokenizer.map(|t| Arc::clone(&t.inner));
        let grammar = CoreCompiledGrammar::load(path, tok_arc)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Self {
            inner: Arc::new(grammar),
        })
    }
}

/// Stateful per-sequence grammar matcher with zero-copy NumPy/buffer masking.
#[pyclass(name = "SchemaMatcher", module = "schemamask._schemamask")]
pub struct PySchemaMatcher {
    inner: CoreSchemaMatcher,
}

#[pymethods]
impl PySchemaMatcher {
    #[new]
    fn new(grammar: &PyCompiledGrammar) -> Self {
        Self {
            inner: CoreSchemaMatcher::new(Arc::clone(&grammar.inner)),
        }
    }

    fn advance_token(&mut self, token_id: u32) -> PyResult<()> {
        self.inner
            .advance_token(token_id)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    fn advance_tokens(&mut self, token_ids: Vec<u32>) -> PyResult<()> {
        for tid in token_ids {
            self.inner
                .advance_token(tid)
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
        }
        Ok(())
    }

    /// Writes the allowed-token bitmask directly into a contiguous writable
    /// `uint64` or `uint8` buffer (e.g., `numpy.ndarray`) with zero allocations.
    fn fill_bitmask(&self, out: &Bound<'_, PyAny>) -> PyResult<()> {
        if let Ok(buf64) = PyBuffer::<u64>::get(out) {
            if buf64.readonly() || !buf64.is_c_contiguous() {
                return Err(PyValueError::new_err(
                    "bitmask buffer must be writable and C-contiguous",
                ));
            }
            let len = buf64.item_count();
            if len < self.inner.grammar().bitmask_len() {
                return Err(PyValueError::new_err(format!(
                    "uint64 bitmask buffer too small: got {len}, need {}",
                    self.inner.grammar().bitmask_len()
                )));
            }
            // SAFETY: verified writable, C-contiguous `u64` buffer of length `len` under GIL.
            let slice = unsafe { std::slice::from_raw_parts_mut(buf64.buf_ptr() as *mut u64, len) };
            self.inner.fill_bitmask(slice);
            return Ok(());
        }

        if let Ok(buf8) = PyBuffer::<u8>::get(out) {
            if buf8.readonly() || !buf8.is_c_contiguous() {
                return Err(PyValueError::new_err(
                    "uint8 bitmask buffer must be writable and C-contiguous",
                ));
            }
            let needed_bytes = self.inner.grammar().vocab_size().div_ceil(8);
            let len = buf8.item_count();
            if len < needed_bytes {
                return Err(PyValueError::new_err(format!(
                    "uint8 bitmask buffer too small: got {len}, need {needed_bytes}"
                )));
            }
            let mask = self.inner.current_bitmask();
            // SAFETY: little-endian byte view of `[u64]` has bit `tid` at `byte[tid >> 3] & (1 << (tid & 7))`.
            let src_bytes = unsafe {
                std::slice::from_raw_parts(
                    mask.as_ptr() as *const u8,
                    std::mem::size_of_val(mask),
                )
            };
            // SAFETY: verified writable, C-contiguous `u8` buffer of length `len` under GIL.
            let dst = unsafe { std::slice::from_raw_parts_mut(buf8.buf_ptr() as *mut u8, len) };
            dst[..needed_bytes].copy_from_slice(&src_bytes[..needed_bytes]);
            if len > needed_bytes {
                dst[needed_bytes..].fill(0);
            }
            return Ok(());
        }

        Err(PyValueError::new_err(
            "out must be a contiguous writable uint64 or uint8 buffer",
        ))
    }

    /// Masks disallowed logits in-place to `-inf` on a contiguous writable `float32` buffer.
    fn apply_logits_mask(&self, logits: &Bound<'_, PyAny>) -> PyResult<()> {
        let buf = PyBuffer::<f32>::get(logits).map_err(|_| {
            PyValueError::new_err("logits must be a contiguous writable float32 buffer")
        })?;
        if buf.readonly() || !buf.is_c_contiguous() {
            return Err(PyValueError::new_err(
                "logits buffer must be writable and C-contiguous",
            ));
        }
        let len = buf.item_count();
        // SAFETY: verified writable, C-contiguous `f32` buffer of length `len` under GIL.
        let slice = unsafe { std::slice::from_raw_parts_mut(buf.buf_ptr() as *mut f32, len) };
        self.inner.apply_logits_mask(slice);
        Ok(())
    }

    fn is_complete(&self) -> bool {
        self.inner.is_complete()
    }

    fn is_finished(&self) -> bool {
        self.inner.is_finished()
    }

    #[getter]
    fn current_state(&self) -> u32 {
        self.inner.current_state()
    }

    fn reset(&mut self) {
        self.inner.reset();
    }

    /// Clones this matcher's current DFA state and completion status.
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
        }
    }

    /// Advances the matcher atomically by raw UTF-8/JSON bytes.
    fn advance_bytes(&mut self, data: &[u8]) -> PyResult<()> {
        self.inner
            .advance_bytes(data)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// Peeks the deterministic forced byte span from the current state without mutating state.
    #[pyo3(signature = (skip_optional_whitespace=true, max_bytes=4096))]
    fn peek_jump_forward_bytes<'py>(
        &self,
        py: Python<'py>,
        skip_optional_whitespace: bool,
        max_bytes: usize,
    ) -> Bound<'py, PyBytes> {
        let bytes = self
            .inner
            .peek_jump_forward_bytes(skip_optional_whitespace, max_bytes);
        PyBytes::new(py, &bytes)
    }

    /// Advances through the deterministic forced byte span from the current state and returns it.
    #[pyo3(signature = (skip_optional_whitespace=true, max_bytes=4096))]
    fn jump_forward_bytes<'py>(
        &mut self,
        py: Python<'py>,
        skip_optional_whitespace: bool,
        max_bytes: usize,
    ) -> Bound<'py, PyBytes> {
        let bytes = self
            .inner
            .jump_forward_bytes(skip_optional_whitespace, max_bytes);
        PyBytes::new(py, &bytes)
    }

    /// Advances through the deterministic forced byte span using longest-prefix vocabulary tokens.
    #[pyo3(signature = (skip_optional_whitespace=true, max_bytes=4096))]
    fn jump_forward_tokens(
        &mut self,
        skip_optional_whitespace: bool,
        max_bytes: usize,
    ) -> Vec<u32> {
        self.inner
            .jump_forward_tokens(skip_optional_whitespace, max_bytes)
    }
}

/// Applies grammar masks across a batch of `SchemaMatcher`s onto a contiguous 2D `[batch, vocab]`
/// `float32` buffer in a single FFI call with zero heap allocations.
#[pyfunction]
fn apply_batch_logits_mask(
    matchers: Vec<PyRef<'_, PySchemaMatcher>>,
    logits: &Bound<'_, PyAny>,
) -> PyResult<()> {
    let buf = PyBuffer::<f32>::get(logits).map_err(|_| {
        PyValueError::new_err("logits must be a contiguous writable float32 buffer")
    })?;
    if buf.readonly() || !buf.is_c_contiguous() {
        return Err(PyValueError::new_err(
            "logits buffer must be writable and C-contiguous",
        ));
    }
    let shape = buf.shape();
    if shape.len() != 2 {
        return Err(PyValueError::new_err(format!(
            "expected 2D [batch, vocab] logits buffer, got {}D",
            shape.len()
        )));
    }
    let batch = shape[0];
    let stride = shape[1];
    if matchers.len() != batch {
        return Err(PyValueError::new_err(format!(
            "matcher count ({}) does not match batch size ({batch})",
            matchers.len()
        )));
    }
    let total = buf.item_count();
    if total != batch * stride {
        return Err(PyRuntimeError::new_err("buffer item_count mismatch"));
    }
    // SAFETY: verified 2D writable, C-contiguous `f32` buffer of `batch * stride` elements under GIL.
    let slice = unsafe { std::slice::from_raw_parts_mut(buf.buf_ptr() as *mut f32, total) };
    for (row_idx, m) in matchers.iter().enumerate() {
        let start = row_idx * stride;
        m.inner.apply_logits_mask(&mut slice[start..start + stride]);
    }
    Ok(())
}

/// Returns the underlying core version.
#[pyfunction]
fn core_version() -> &'static str {
    schemamask_core::version()
}

#[pymodule]
fn _schemamask(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyTokenizerIndex>()?;
    m.add_class::<PyCompiledGrammar>()?;
    m.add_class::<PySchemaMatcher>()?;
    m.add_function(wrap_pyfunction!(apply_batch_logits_mask, m)?)?;
    m.add_function(wrap_pyfunction!(core_version, m)?)?;
    Ok(())
}
