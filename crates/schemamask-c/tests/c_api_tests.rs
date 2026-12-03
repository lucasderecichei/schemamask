use std::ffi::{CStr, CString};
use std::ptr;

use schemamask_c::*;

fn minimal_tokenizer_json() -> CString {
    let mut vocab = String::from("{");
    for b in 0x20u8..=0x7Eu8 {
        let ch = match b {
            b'"' => "\\\"".to_string(),
            b'\\' => "\\\\".to_string(),
            other => (other as char).to_string(),
        };
        vocab.push_str(&format!(r#""{ch}": {b},"#));
    }
    vocab.push_str(r#""<|im_end|>": 127}"#);
    let json = format!(
        r#"{{
            "version": "1.0",
            "added_tokens": [{{"id": 127, "content": "<|im_end|>", "special": true}}],
            "model": {{"type": "BPE", "vocab": {vocab}, "merges": []}}
        }}"#
    );
    CString::new(json).unwrap()
}

#[test]
fn test_c_abi_end_to_end_and_llama_sampler() {
    unsafe {
        // Null checks
        let mut null_tok: *mut SmTokenizerIndex = ptr::null_mut();
        assert_eq!(
            sm_tokenizer_from_json(ptr::null(), 0, -1, &mut null_tok),
            SmStatus::Null
        );
        assert!(!CStr::from_ptr(sm_last_error()).to_str().unwrap().is_empty());

        // Tokenizer from JSON
        let tok_json = minimal_tokenizer_json();
        let mut tok: *mut SmTokenizerIndex = ptr::null_mut();
        assert_eq!(
            sm_tokenizer_from_json(tok_json.as_ptr(), tok_json.as_bytes().len(), 127, &mut tok),
            SmStatus::Ok
        );
        assert!(!tok.is_null());
        assert_eq!(sm_tokenizer_vocab_size(tok), 128);
        assert_eq!(sm_tokenizer_bitmask_len(tok), 2);

        // Compile schema
        let schema =
            br#"{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"]}"#;
        let mut grammar: *mut SmCompiledGrammar = ptr::null_mut();
        assert_eq!(
            sm_grammar_compile(
                schema.as_ptr() as *const i8,
                schema.len(),
                tok,
                8,
                true,
                true,
                &mut grammar,
            ),
            SmStatus::Ok
        );
        assert!(sm_grammar_num_states(grammar) > 0);
        let ok_json = br#"{"ok": true}"#;
        assert!(sm_grammar_accepts(
            grammar,
            ok_json.as_ptr() as *const i8,
            ok_json.len()
        ));

        // Matcher + jump-forward + llama_token_data masking
        let mut matcher: *mut SmSchemaMatcher = ptr::null_mut();
        assert_eq!(sm_matcher_new(grammar, &mut matcher), SmStatus::Ok);

        let mut jumped = [0u8; 64];
        let mut jumped_len = 0usize;
        assert_eq!(
            sm_matcher_jump_forward_bytes(
                matcher,
                true,
                jumped.as_mut_ptr(),
                jumped.len(),
                &mut jumped_len
            ),
            SmStatus::Ok
        );
        assert_eq!(&jumped[..jumped_len], br#"{"ok":"#);

        // Apply llama_token_data mask: 't' (116) and 'f' (102) allowed, 'x' (120) masked to -inf
        let mut candidates = [
            SmLlamaTokenData {
                id: b't' as i32,
                logit: 1.5,
                p: 0.0,
            },
            SmLlamaTokenData {
                id: b'f' as i32,
                logit: 0.5,
                p: 0.0,
            },
            SmLlamaTokenData {
                id: b'x' as i32,
                logit: 9.0,
                p: 0.0,
            },
        ];
        assert_eq!(
            sm_matcher_apply_llama_token_data(matcher, candidates.as_mut_ptr(), candidates.len()),
            SmStatus::Ok
        );
        assert_eq!(candidates[0].logit, 1.5);
        assert_eq!(candidates[1].logit, 0.5);
        assert!(candidates[2].logit.is_infinite() && candidates[2].logit.is_sign_negative());

        // Advance remaining bytes + EOS
        let rest = b"true}";
        assert_eq!(
            sm_matcher_advance_bytes(matcher, rest.as_ptr(), rest.len()),
            SmStatus::Ok
        );
        assert!(sm_matcher_is_complete(matcher));
        assert_eq!(sm_matcher_advance_token(matcher, 127), SmStatus::Ok);
        assert!(sm_matcher_is_finished(matcher));

        // Fill bitmask u64 & u8
        let mut mask_u64 = [0u64; 2];
        assert_eq!(
            sm_matcher_fill_bitmask_u64(matcher, mask_u64.as_mut_ptr(), 2),
            SmStatus::Ok
        );
        assert_eq!(mask_u64[1], 1u64 << (127 - 64));

        // Clone + reset
        let mut cloned: *mut SmSchemaMatcher = ptr::null_mut();
        assert_eq!(sm_matcher_clone(matcher, &mut cloned), SmStatus::Ok);
        assert!(sm_matcher_is_finished(cloned));
        assert_eq!(sm_matcher_reset(cloned), SmStatus::Ok);
        assert!(!sm_matcher_is_finished(cloned));
        assert_eq!(sm_matcher_current_state(cloned), 0);

        sm_matcher_free(cloned);
        sm_matcher_free(matcher);
        sm_grammar_free(grammar);
        sm_tokenizer_free(tok);
    }
}
