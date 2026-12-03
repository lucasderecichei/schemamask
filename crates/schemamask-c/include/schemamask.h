#ifndef SCHEMAMASK_H
#define SCHEMAMASK_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum SmStatus {
    SM_OK = 0,
    SM_ERR_NULL = 1,
    SM_ERR_INVALID_UTF8 = 2,
    SM_ERR_SCHEMA = 3,
    SM_ERR_TOKENIZER = 4,
    SM_ERR_MATCH = 5,
    SM_ERR_BUFFER_TOO_SMALL = 6,
    SM_ERR_IO = 7
} SmStatus;

typedef struct SmTokenizerIndex SmTokenizerIndex;
typedef struct SmCompiledGrammar SmCompiledGrammar;
typedef struct SmSchemaMatcher SmSchemaMatcher;

/* Binary-compatible with llama.cpp's `llama_token_data`. */
typedef struct SmLlamaTokenData {
    int32_t id;
    float logit;
    float p;
} SmLlamaTokenData;

/* Returns a thread-local NUL-terminated error string from the last failed call. */
const char* sm_last_error(void);
const char* sm_core_version(void);

/* TokenizerIndex lifecycle & serialization */
SmStatus sm_tokenizer_from_file(const char* path, int64_t eos_token_id, SmTokenizerIndex** out);
SmStatus sm_tokenizer_from_json(const char* json_ptr, size_t json_len, int64_t eos_token_id, SmTokenizerIndex** out);
SmStatus sm_tokenizer_load(const char* path, SmTokenizerIndex** out);
SmStatus sm_tokenizer_save(const SmTokenizerIndex* tok, const char* path);
void sm_tokenizer_free(SmTokenizerIndex* tok);
size_t sm_tokenizer_vocab_size(const SmTokenizerIndex* tok);
size_t sm_tokenizer_bitmask_len(const SmTokenizerIndex* tok);

/* CompiledGrammar lifecycle & serialization */
SmStatus sm_grammar_compile(
    const char* schema_json,
    size_t schema_len,
    const SmTokenizerIndex* tok,
    size_t max_depth,
    bool precompute,
    bool allow_root_whitespace,
    SmCompiledGrammar** out
);
SmStatus sm_grammar_load(const char* path, const SmTokenizerIndex* tok_opt, SmCompiledGrammar** out);
SmStatus sm_grammar_save(const SmCompiledGrammar* grammar, const char* path, bool include_tokenizer);
void sm_grammar_free(SmCompiledGrammar* grammar);
void sm_grammar_precompute_all(const SmCompiledGrammar* grammar);
uint32_t sm_grammar_num_states(const SmCompiledGrammar* grammar);
bool sm_grammar_accepts(const SmCompiledGrammar* grammar, const char* text, size_t text_len);

/* SchemaMatcher lifecycle & decoding hot path */
SmStatus sm_matcher_new(const SmCompiledGrammar* grammar, SmSchemaMatcher** out);
SmStatus sm_matcher_clone(const SmSchemaMatcher* matcher, SmSchemaMatcher** out);
void sm_matcher_free(SmSchemaMatcher* matcher);
SmStatus sm_matcher_reset(SmSchemaMatcher* matcher);
SmStatus sm_matcher_advance_token(SmSchemaMatcher* matcher, uint32_t token_id);
SmStatus sm_matcher_advance_bytes(SmSchemaMatcher* matcher, const uint8_t* data, size_t len);
SmStatus sm_matcher_fill_bitmask_u64(const SmSchemaMatcher* matcher, uint64_t* out, size_t len);
SmStatus sm_matcher_fill_bitmask_u8(const SmSchemaMatcher* matcher, uint8_t* out, size_t len);
SmStatus sm_matcher_apply_logits_mask_f32(const SmSchemaMatcher* matcher, float* logits, size_t len);
SmStatus sm_matcher_apply_llama_token_data(const SmSchemaMatcher* matcher, SmLlamaTokenData* data, size_t len);
SmStatus sm_matcher_jump_forward_bytes(
    SmSchemaMatcher* matcher,
    bool skip_optional_whitespace,
    uint8_t* out,
    size_t cap,
    size_t* out_len
);
SmStatus sm_matcher_jump_forward_tokens(
    SmSchemaMatcher* matcher,
    bool skip_optional_whitespace,
    uint32_t* out,
    size_t cap,
    size_t* out_len
);
bool sm_matcher_is_complete(const SmSchemaMatcher* matcher);
bool sm_matcher_is_finished(const SmSchemaMatcher* matcher);
uint32_t sm_matcher_current_state(const SmSchemaMatcher* matcher);

#ifdef __cplusplus
}
#endif

#endif /* SCHEMAMASK_H */
