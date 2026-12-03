//! C ABI (`schemamask-c`) for embedding `schemamask-core` in C/C++, `llama.cpp`, Go, Zig, and Swift.

use std::cell::RefCell;
use std::ffi::{c_char, CStr, CString};
use std::slice;
use std::sync::Arc;

use schemamask_core::{
    compile_schema_str, CompileOptions, CompiledGrammar, SchemaError, SchemaMatcher,
    TokenizerError, TokenizerIndex,
};

/// Status codes returned by C ABI functions.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SmStatus {
    Ok = 0,
    Null = 1,
    InvalidUtf8 = 2,
    Schema = 3,
    Tokenizer = 4,
    Match = 5,
    BufferTooSmall = 6,
    Io = 7,
}

/// Binary-compatible mirror of `llama.cpp`'s `llama_token_data` struct.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SmLlamaTokenData {
    pub id: i32,
    pub logit: f32,
    pub p: f32,
}

/// Opaque C handle wrapping an `Arc<TokenizerIndex>`.
pub struct SmTokenizerIndex {
    inner: Arc<TokenizerIndex>,
}

/// Opaque C handle wrapping an `Arc<CompiledGrammar>`.
pub struct SmCompiledGrammar {
    inner: Arc<CompiledGrammar>,
}

/// Opaque C handle wrapping a `SchemaMatcher`.
pub struct SmSchemaMatcher {
    inner: SchemaMatcher,
}

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::new("").unwrap());
}

fn set_last_error(msg: impl Into<String>) {
    let sanitized = msg.into().replace('\0', " ");
    let cstr = CString::new(sanitized).unwrap_or_else(|_| CString::new("unknown error").unwrap());
    LAST_ERROR.with(|cell| {
        *cell.borrow_mut() = cstr;
    });
}

fn clear_last_error() {
    LAST_ERROR.with(|cell| {
        if !cell.borrow().as_bytes().is_empty() {
            *cell.borrow_mut() = CString::new("").unwrap();
        }
    });
}

unsafe fn cstr_to_str<'a>(ptr: *const c_char, name: &str) -> Result<&'a str, SmStatus> {
    if ptr.is_null() {
        set_last_error(format!("{name} must not be null"));
        return Err(SmStatus::Null);
    }
    match CStr::from_ptr(ptr).to_str() {
        Ok(s) => Ok(s),
        Err(e) => {
            set_last_error(format!("{name} is not valid UTF-8: {e}"));
            Err(SmStatus::InvalidUtf8)
        }
    }
}

unsafe fn ptr_len_to_str<'a>(
    ptr: *const c_char,
    len: usize,
    name: &str,
) -> Result<&'a str, SmStatus> {
    if ptr.is_null() {
        set_last_error(format!("{name} must not be null"));
        return Err(SmStatus::Null);
    }
    let bytes = slice::from_raw_parts(ptr as *const u8, len);
    match std::str::from_utf8(bytes) {
        Ok(s) => Ok(s),
        Err(e) => {
            set_last_error(format!("{name} is not valid UTF-8: {e}"));
            Err(SmStatus::InvalidUtf8)
        }
    }
}

fn map_tokenizer_err(err: TokenizerError) -> SmStatus {
    let code = match &err {
        TokenizerError::Io(_) => SmStatus::Io,
        _ => SmStatus::Tokenizer,
    };
    set_last_error(err.to_string());
    code
}

fn map_schema_err(err: SchemaError) -> SmStatus {
    let code = match &err {
        SchemaError::Io(_) => SmStatus::Io,
        SchemaError::Tokenizer(_) => SmStatus::Tokenizer,
        _ => SmStatus::Schema,
    };
    set_last_error(err.to_string());
    code
}

/// Returns the thread-local error message for the most recent failed call.
#[no_mangle]
pub extern "C" fn sm_last_error() -> *const c_char {
    LAST_ERROR.with(|cell| cell.borrow().as_ptr())
}

/// Returns the NUL-terminated core version string.
#[no_mangle]
pub extern "C" fn sm_core_version() -> *const c_char {
    // SAFETY: static string literal contains a single trailing NUL and no interior NULs.
    concat!(env!("CARGO_PKG_VERSION"), "\0").as_ptr() as *const c_char
}

/// Loads a Hugging Face `tokenizer.json` file (`eos_token_id < 0` auto-detects).
///
/// # Safety
/// `path` must be a valid NUL-terminated UTF-8 string and `out` must be a valid writable pointer.
#[no_mangle]
pub unsafe extern "C" fn sm_tokenizer_from_file(
    path: *const c_char,
    eos_token_id: i64,
    out: *mut *mut SmTokenizerIndex,
) -> SmStatus {
    if out.is_null() {
        set_last_error("out must not be null");
        return SmStatus::Null;
    }
    let path_str = match cstr_to_str(path, "path") {
        Ok(s) => s,
        Err(e) => return e,
    };
    let eos = (eos_token_id >= 0).then_some(eos_token_id as u32);
    match TokenizerIndex::from_file(path_str, eos) {
        Ok(idx) => {
            clear_last_error();
            *out = Box::into_raw(Box::new(SmTokenizerIndex {
                inner: Arc::new(idx),
            }));
            SmStatus::Ok
        }
        Err(e) => map_tokenizer_err(e),
    }
}

/// Parses a Hugging Face `tokenizer.json` UTF-8 buffer (`eos_token_id < 0` auto-detects).
///
/// # Safety
/// `json_ptr` must be readable for `json_len` bytes and `out` must be writable.
#[no_mangle]
pub unsafe extern "C" fn sm_tokenizer_from_json(
    json_ptr: *const c_char,
    json_len: usize,
    eos_token_id: i64,
    out: *mut *mut SmTokenizerIndex,
) -> SmStatus {
    if out.is_null() {
        set_last_error("out must not be null");
        return SmStatus::Null;
    }
    let json_str = match ptr_len_to_str(json_ptr, json_len, "json_ptr") {
        Ok(s) => s,
        Err(e) => return e,
    };
    let eos = (eos_token_id >= 0).then_some(eos_token_id as u32);
    match TokenizerIndex::from_json_str(json_str, eos) {
        Ok(idx) => {
            clear_last_error();
            *out = Box::into_raw(Box::new(SmTokenizerIndex {
                inner: Arc::new(idx),
            }));
            SmStatus::Ok
        }
        Err(e) => map_tokenizer_err(e),
    }
}

/// Loads a serialized `SMTK0001` tokenizer file from disk.
///
/// # Safety
/// `path` must be a valid NUL-terminated UTF-8 string and `out` must be writable.
#[no_mangle]
pub unsafe extern "C" fn sm_tokenizer_load(
    path: *const c_char,
    out: *mut *mut SmTokenizerIndex,
) -> SmStatus {
    if out.is_null() {
        set_last_error("out must not be null");
        return SmStatus::Null;
    }
    let path_str = match cstr_to_str(path, "path") {
        Ok(s) => s,
        Err(e) => return e,
    };
    match TokenizerIndex::load(path_str) {
        Ok(idx) => {
            clear_last_error();
            *out = Box::into_raw(Box::new(SmTokenizerIndex {
                inner: Arc::new(idx),
            }));
            SmStatus::Ok
        }
        Err(e) => map_tokenizer_err(e),
    }
}

/// Saves a `TokenizerIndex` to disk in binary `SMTK0001` format.
///
/// # Safety
/// `tok` must be a valid pointer and `path` must be a valid NUL-terminated UTF-8 string.
#[no_mangle]
pub unsafe extern "C" fn sm_tokenizer_save(
    tok: *const SmTokenizerIndex,
    path: *const c_char,
) -> SmStatus {
    if tok.is_null() {
        set_last_error("tok must not be null");
        return SmStatus::Null;
    }
    let path_str = match cstr_to_str(path, "path") {
        Ok(s) => s,
        Err(e) => return e,
    };
    match (*tok).inner.save(path_str) {
        Ok(()) => {
            clear_last_error();
            SmStatus::Ok
        }
        Err(e) => map_tokenizer_err(e),
    }
}

/// Frees an `SmTokenizerIndex` allocated by `sm_tokenizer_*`.
///
/// # Safety
/// `tok` must be null or a pointer returned by `sm_tokenizer_*` not previously freed.
#[no_mangle]
pub unsafe extern "C" fn sm_tokenizer_free(tok: *mut SmTokenizerIndex) {
    if !tok.is_null() {
        drop(Box::from_raw(tok));
    }
}

/// Returns the vocabulary size, or `0` if `tok` is null.
///
/// # Safety
/// `tok` must be null or a valid `SmTokenizerIndex` pointer.
#[no_mangle]
pub unsafe extern "C" fn sm_tokenizer_vocab_size(tok: *const SmTokenizerIndex) -> usize {
    if tok.is_null() {
        return 0;
    }
    (*tok).inner.vocab_size()
}

/// Returns the `uint64` bitmask word count, or `0` if `tok` is null.
///
/// # Safety
/// `tok` must be null or a valid `SmTokenizerIndex` pointer.
#[no_mangle]
pub unsafe extern "C" fn sm_tokenizer_bitmask_len(tok: *const SmTokenizerIndex) -> usize {
    if tok.is_null() {
        return 0;
    }
    (*tok).inner.bitmask_len()
}

/// Compiles a JSON Schema string into an `SmCompiledGrammar`.
///
/// # Safety
/// `schema_json` must be readable for `schema_len` bytes; `tok` and `out` must be valid pointers.
#[no_mangle]
pub unsafe extern "C" fn sm_grammar_compile(
    schema_json: *const c_char,
    schema_len: usize,
    tok: *const SmTokenizerIndex,
    max_depth: usize,
    precompute: bool,
    allow_root_whitespace: bool,
    out: *mut *mut SmCompiledGrammar,
) -> SmStatus {
    if tok.is_null() || out.is_null() {
        set_last_error("tok and out must not be null");
        return SmStatus::Null;
    }
    let schema_str = match ptr_len_to_str(schema_json, schema_len, "schema_json") {
        Ok(s) => s,
        Err(e) => return e,
    };
    let options = CompileOptions {
        max_depth,
        allow_root_whitespace,
        ..CompileOptions::default()
    };
    let dfa = match compile_schema_str(schema_str, &options) {
        Ok(d) => d,
        Err(e) => return map_schema_err(e),
    };
    let grammar = Arc::new(CompiledGrammar::new(dfa, Arc::clone(&(*tok).inner)));
    if precompute {
        grammar.precompute_all();
    }
    clear_last_error();
    *out = Box::into_raw(Box::new(SmCompiledGrammar { inner: grammar }));
    SmStatus::Ok
}

/// Loads a serialized `SMGR0001` grammar file (`tok_opt` may be null if embedded).
///
/// # Safety
/// `path` must be a valid NUL-terminated UTF-8 string; `tok_opt` may be null; `out` must be writable.
#[no_mangle]
pub unsafe extern "C" fn sm_grammar_load(
    path: *const c_char,
    tok_opt: *const SmTokenizerIndex,
    out: *mut *mut SmCompiledGrammar,
) -> SmStatus {
    if out.is_null() {
        set_last_error("out must not be null");
        return SmStatus::Null;
    }
    let path_str = match cstr_to_str(path, "path") {
        Ok(s) => s,
        Err(e) => return e,
    };
    let tok_arc = if tok_opt.is_null() {
        None
    } else {
        Some(Arc::clone(&(*tok_opt).inner))
    };
    match CompiledGrammar::load(path_str, tok_arc) {
        Ok(g) => {
            clear_last_error();
            *out = Box::into_raw(Box::new(SmCompiledGrammar { inner: Arc::new(g) }));
            SmStatus::Ok
        }
        Err(e) => map_schema_err(e),
    }
}

/// Saves a `CompiledGrammar` to disk in binary `SMGR0001` format.
///
/// # Safety
/// `grammar` must be valid and `path` must be a valid NUL-terminated UTF-8 string.
#[no_mangle]
pub unsafe extern "C" fn sm_grammar_save(
    grammar: *const SmCompiledGrammar,
    path: *const c_char,
    include_tokenizer: bool,
) -> SmStatus {
    if grammar.is_null() {
        set_last_error("grammar must not be null");
        return SmStatus::Null;
    }
    let path_str = match cstr_to_str(path, "path") {
        Ok(s) => s,
        Err(e) => return e,
    };
    match (*grammar).inner.save(path_str, include_tokenizer) {
        Ok(()) => {
            clear_last_error();
            SmStatus::Ok
        }
        Err(e) => map_schema_err(e),
    }
}

/// Frees an `SmCompiledGrammar`.
///
/// # Safety
/// `grammar` must be null or a valid pointer returned by `sm_grammar_*`.
#[no_mangle]
pub unsafe extern "C" fn sm_grammar_free(grammar: *mut SmCompiledGrammar) {
    if !grammar.is_null() {
        drop(Box::from_raw(grammar));
    }
}

/// Eagerly precomputes all DFA state bitmasks.
///
/// # Safety
/// `grammar` must be null or a valid `SmCompiledGrammar` pointer.
#[no_mangle]
pub unsafe extern "C" fn sm_grammar_precompute_all(grammar: *const SmCompiledGrammar) {
    if !grammar.is_null() {
        (*grammar).inner.precompute_all();
    }
}

/// Returns the number of live DFA states.
///
/// # Safety
/// `grammar` must be null or a valid `SmCompiledGrammar` pointer.
#[no_mangle]
pub unsafe extern "C" fn sm_grammar_num_states(grammar: *const SmCompiledGrammar) -> u32 {
    if grammar.is_null() {
        return 0;
    }
    (*grammar).inner.dfa().num_states()
}

/// Returns `true` if `text` (`text_len` bytes) is accepted by the compiled grammar DFA.
///
/// # Safety
/// `grammar` must be valid and `text` must be readable for `text_len` bytes.
#[no_mangle]
pub unsafe extern "C" fn sm_grammar_accepts(
    grammar: *const SmCompiledGrammar,
    text: *const c_char,
    text_len: usize,
) -> bool {
    if grammar.is_null() || text.is_null() {
        return false;
    }
    let bytes = slice::from_raw_parts(text as *const u8, text_len);
    (*grammar).inner.dfa().accepts_bytes(bytes)
}

/// Creates a new `SmSchemaMatcher` positioned at the start state.
///
/// # Safety
/// `grammar` and `out` must be valid non-null pointers.
#[no_mangle]
pub unsafe extern "C" fn sm_matcher_new(
    grammar: *const SmCompiledGrammar,
    out: *mut *mut SmSchemaMatcher,
) -> SmStatus {
    if grammar.is_null() || out.is_null() {
        set_last_error("grammar and out must not be null");
        return SmStatus::Null;
    }
    clear_last_error();
    *out = Box::into_raw(Box::new(SmSchemaMatcher {
        inner: (*grammar).inner.matcher(),
    }));
    SmStatus::Ok
}

/// Clones an existing `SmSchemaMatcher`.
///
/// # Safety
/// `matcher` and `out` must be valid non-null pointers.
#[no_mangle]
pub unsafe extern "C" fn sm_matcher_clone(
    matcher: *const SmSchemaMatcher,
    out: *mut *mut SmSchemaMatcher,
) -> SmStatus {
    if matcher.is_null() || out.is_null() {
        set_last_error("matcher and out must not be null");
        return SmStatus::Null;
    }
    clear_last_error();
    *out = Box::into_raw(Box::new(SmSchemaMatcher {
        inner: (*matcher).inner.clone(),
    }));
    SmStatus::Ok
}

/// Frees an `SmSchemaMatcher`.
///
/// # Safety
/// `matcher` must be null or a valid pointer returned by `sm_matcher_new`/`sm_matcher_clone`.
#[no_mangle]
pub unsafe extern "C" fn sm_matcher_free(matcher: *mut SmSchemaMatcher) {
    if !matcher.is_null() {
        drop(Box::from_raw(matcher));
    }
}

/// Resets `matcher` back to the start state.
///
/// # Safety
/// `matcher` must be a valid non-null pointer.
#[no_mangle]
pub unsafe extern "C" fn sm_matcher_reset(matcher: *mut SmSchemaMatcher) -> SmStatus {
    if matcher.is_null() {
        set_last_error("matcher must not be null");
        return SmStatus::Null;
    }
    (*matcher).inner.reset();
    clear_last_error();
    SmStatus::Ok
}

/// Advances `matcher` by consuming `token_id`.
///
/// # Safety
/// `matcher` must be a valid non-null pointer.
#[no_mangle]
pub unsafe extern "C" fn sm_matcher_advance_token(
    matcher: *mut SmSchemaMatcher,
    token_id: u32,
) -> SmStatus {
    if matcher.is_null() {
        set_last_error("matcher must not be null");
        return SmStatus::Null;
    }
    match (*matcher).inner.advance_token(token_id) {
        Ok(()) => {
            clear_last_error();
            SmStatus::Ok
        }
        Err(e) => {
            set_last_error(e.to_string());
            SmStatus::Match
        }
    }
}

/// Advances `matcher` atomically by raw bytes.
///
/// # Safety
/// `matcher` must be non-null and `data` must be readable for `len` bytes.
#[no_mangle]
pub unsafe extern "C" fn sm_matcher_advance_bytes(
    matcher: *mut SmSchemaMatcher,
    data: *const u8,
    len: usize,
) -> SmStatus {
    if matcher.is_null() || (data.is_null() && len > 0) {
        set_last_error("matcher and data must not be null");
        return SmStatus::Null;
    }
    let slice = if len == 0 {
        &[]
    } else {
        slice::from_raw_parts(data, len)
    };
    match (*matcher).inner.advance_bytes(slice) {
        Ok(()) => {
            clear_last_error();
            SmStatus::Ok
        }
        Err(e) => {
            set_last_error(e.to_string());
            SmStatus::Match
        }
    }
}

/// Writes the packed `uint64` allowed-token bitmask into `out` (`len` in `uint64_t` elements).
///
/// # Safety
/// `matcher` must be valid and `out` must be writable for `len` `u64` elements.
#[no_mangle]
pub unsafe extern "C" fn sm_matcher_fill_bitmask_u64(
    matcher: *const SmSchemaMatcher,
    out: *mut u64,
    len: usize,
) -> SmStatus {
    if matcher.is_null() || out.is_null() {
        set_last_error("matcher and out must not be null");
        return SmStatus::Null;
    }
    let needed = (*matcher).inner.grammar().bitmask_len();
    if len < needed {
        set_last_error(format!(
            "u64 bitmask buffer too small: got {len}, need {needed}"
        ));
        return SmStatus::BufferTooSmall;
    }
    let dst = slice::from_raw_parts_mut(out, len);
    (*matcher).inner.fill_bitmask(dst);
    clear_last_error();
    SmStatus::Ok
}

/// Writes the packed `uint8` allowed-token bitmask into `out` (`len` in bytes).
///
/// # Safety
/// `matcher` must be valid and `out` must be writable for `len` bytes.
#[no_mangle]
pub unsafe extern "C" fn sm_matcher_fill_bitmask_u8(
    matcher: *const SmSchemaMatcher,
    out: *mut u8,
    len: usize,
) -> SmStatus {
    if matcher.is_null() || out.is_null() {
        set_last_error("matcher and out must not be null");
        return SmStatus::Null;
    }
    let needed = (*matcher).inner.grammar().vocab_size().div_ceil(8);
    if len < needed {
        set_last_error(format!(
            "u8 bitmask buffer too small: got {len}, need {needed}"
        ));
        return SmStatus::BufferTooSmall;
    }
    let mask = (*matcher).inner.current_bitmask();
    let src_bytes = slice::from_raw_parts(mask.as_ptr() as *const u8, std::mem::size_of_val(mask));
    let dst = slice::from_raw_parts_mut(out, len);
    dst[..needed].copy_from_slice(&src_bytes[..needed]);
    if len > needed {
        dst[needed..].fill(0);
    }
    clear_last_error();
    SmStatus::Ok
}

/// Applies the grammar mask in-place onto `logits` (`-inf` for disallowed tokens).
///
/// # Safety
/// `matcher` must be valid and `logits` must be writable for `len` `f32` elements.
#[no_mangle]
pub unsafe extern "C" fn sm_matcher_apply_logits_mask_f32(
    matcher: *const SmSchemaMatcher,
    logits: *mut f32,
    len: usize,
) -> SmStatus {
    if matcher.is_null() || (logits.is_null() && len > 0) {
        set_last_error("matcher and logits must not be null");
        return SmStatus::Null;
    }
    if len > 0 {
        let slice = slice::from_raw_parts_mut(logits, len);
        (*matcher).inner.apply_logits_mask(slice);
    }
    clear_last_error();
    SmStatus::Ok
}

/// Applies the grammar mask directly onto an array of `llama.cpp`-compatible `SmLlamaTokenData`.
///
/// # Safety
/// `matcher` must be valid and `data` must be writable for `len` `SmLlamaTokenData` entries.
#[no_mangle]
pub unsafe extern "C" fn sm_matcher_apply_llama_token_data(
    matcher: *const SmSchemaMatcher,
    data: *mut SmLlamaTokenData,
    len: usize,
) -> SmStatus {
    if matcher.is_null() || (data.is_null() && len > 0) {
        set_last_error("matcher and data must not be null");
        return SmStatus::Null;
    }
    if len > 0 {
        let m = &(*matcher).inner;
        let mask = m.current_bitmask();
        let vocab_size = m.grammar().vocab_size();
        let slice = slice::from_raw_parts_mut(data, len);
        for item in slice {
            if item.id < 0
                || (item.id as usize) >= vocab_size
                || (mask[(item.id as usize) >> 6] & (1u64 << ((item.id as usize) & 63))) == 0
            {
                item.logit = f32::NEG_INFINITY;
            }
        }
    }
    clear_last_error();
    SmStatus::Ok
}

/// Advances `matcher` through deterministic forced bytes and copies them into `out`.
///
/// Sets `*out_len` to the total forced byte count; if `cap < *out_len` (and `out` is too small),
/// returns `SM_ERR_BUFFER_TOO_SMALL` without advancing `matcher`!
///
/// # Safety
/// `matcher` and `out_len` must be non-null; `out` must be writable for `cap` bytes if `cap > 0`.
#[no_mangle]
pub unsafe extern "C" fn sm_matcher_jump_forward_bytes(
    matcher: *mut SmSchemaMatcher,
    skip_optional_whitespace: bool,
    out: *mut u8,
    cap: usize,
    out_len: *mut usize,
) -> SmStatus {
    if matcher.is_null() || out_len.is_null() {
        set_last_error("matcher and out_len must not be null");
        return SmStatus::Null;
    }
    let peeked = (*matcher)
        .inner
        .peek_jump_forward_bytes(skip_optional_whitespace, cap.max(4096));
    *out_len = peeked.len();
    if peeked.len() > cap {
        set_last_error(format!(
            "jump_forward_bytes buffer too small: need {}, got {cap}",
            peeked.len()
        ));
        return SmStatus::BufferTooSmall;
    }
    if !peeked.is_empty() {
        if out.is_null() {
            set_last_error("out must not be null");
            return SmStatus::Null;
        }
        let jumped = (*matcher)
            .inner
            .jump_forward_bytes(skip_optional_whitespace, cap);
        let dst = slice::from_raw_parts_mut(out, jumped.len());
        dst.copy_from_slice(&jumped);
        *out_len = jumped.len();
    }
    clear_last_error();
    SmStatus::Ok
}

/// Advances `matcher` through deterministic forced tokens and writes up to `cap` token IDs to `out`.
///
/// # Safety
/// `matcher` and `out_len` must be non-null; `out` must be writable for `cap` `u32` entries.
#[no_mangle]
pub unsafe extern "C" fn sm_matcher_jump_forward_tokens(
    matcher: *mut SmSchemaMatcher,
    skip_optional_whitespace: bool,
    out: *mut u32,
    cap: usize,
    out_len: *mut usize,
) -> SmStatus {
    if matcher.is_null() || out_len.is_null() {
        set_last_error("matcher and out_len must not be null");
        return SmStatus::Null;
    }
    let tokens = (*matcher)
        .inner
        .jump_forward_tokens(skip_optional_whitespace, 4096);
    if tokens.len() > cap {
        *out_len = cap;
        if cap > 0 && !out.is_null() {
            let dst = slice::from_raw_parts_mut(out, cap);
            dst.copy_from_slice(&tokens[..cap]);
        }
        // Only note truncation if caller couldn't fit all tokens.
        clear_last_error();
        return SmStatus::Ok;
    }
    *out_len = tokens.len();
    if !tokens.is_empty() {
        if out.is_null() {
            set_last_error("out must not be null");
            return SmStatus::Null;
        }
        let dst = slice::from_raw_parts_mut(out, tokens.len());
        dst.copy_from_slice(&tokens);
    }
    clear_last_error();
    SmStatus::Ok
}

/// Returns `true` if `matcher` is in an accepting state or already finished.
///
/// # Safety
/// `matcher` must be null or a valid `SmSchemaMatcher` pointer.
#[no_mangle]
pub unsafe extern "C" fn sm_matcher_is_complete(matcher: *const SmSchemaMatcher) -> bool {
    !matcher.is_null() && (*matcher).inner.is_complete()
}

/// Returns `true` if `matcher` has already consumed EOS.
///
/// # Safety
/// `matcher` must be null or a valid `SmSchemaMatcher` pointer.
#[no_mangle]
pub unsafe extern "C" fn sm_matcher_is_finished(matcher: *const SmSchemaMatcher) -> bool {
    !matcher.is_null() && (*matcher).inner.is_finished()
}

/// Returns the current DFA state ID.
///
/// # Safety
/// `matcher` must be null or a valid `SmSchemaMatcher` pointer.
#[no_mangle]
pub unsafe extern "C" fn sm_matcher_current_state(matcher: *const SmSchemaMatcher) -> u32 {
    if matcher.is_null() {
        return u32::MAX;
    }
    (*matcher).inner.current_state()
}
