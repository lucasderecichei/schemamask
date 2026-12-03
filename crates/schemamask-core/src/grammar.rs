//! Compiled grammar bitmask engine and zero-allocation per-step `SchemaMatcher`.

use std::fs;
use std::path::Path;
use std::sync::{Arc, OnceLock};

use crate::dfa::{Dfa, DEAD_STATE};
use crate::error::{MatchError, SchemaError};
use crate::tokenizer::TokenizerIndex;

/// Combines a minimised byte-level [`Dfa`] with a [`TokenizerIndex`] prefix trie
/// and thread-safe lazy per-state bitmask caching.
pub struct CompiledGrammar {
    dfa: Dfa,
    tokenizer: Arc<TokenizerIndex>,
    bitmask_len: usize,
    /// Per-DFA-state cached bitmask (`OnceLock` gives lock-free ~1ns reads once populated).
    cache: Vec<OnceLock<Box<[u64]>>>,
    /// Precomputed EOS-only bitmask returned when `SchemaMatcher` has already finished on EOS.
    eos_only_mask: Box<[u64]>,
}

impl CompiledGrammar {
    /// Creates a new [`CompiledGrammar`] with lazy bitmask computation.
    pub fn new(dfa: Dfa, tokenizer: Arc<TokenizerIndex>) -> Self {
        let num_states = dfa.num_states() as usize;
        let bitmask_len = tokenizer.bitmask_len();
        let mut cache = Vec::with_capacity(num_states);
        cache.resize_with(num_states, OnceLock::new);

        let mut eos_only = vec![0u64; bitmask_len];
        for &eos_id in tokenizer.eos_token_ids() {
            let idx = eos_id as usize;
            if idx < tokenizer.vocab_size() {
                eos_only[idx >> 6] |= 1u64 << (idx & 63);
            }
        }

        Self {
            dfa,
            tokenizer,
            bitmask_len,
            cache,
            eos_only_mask: eos_only.into_boxed_slice(),
        }
    }

    /// Eagerly computes and caches the allowed-token bitmask for every live DFA state.
    ///
    /// Useful for small-to-medium DFAs when deterministic cold-free inference latency is desired.
    pub fn precompute_all(&self) {
        for state in 0..self.dfa.num_states() {
            let _ = self.get_or_compute_mask(state);
        }
    }

    /// Returns the number of `u64` words in a vocabulary bitmask (`ceil(vocab_size / 64)`).
    #[inline]
    pub fn bitmask_len(&self) -> usize {
        self.bitmask_len
    }

    /// Returns the tokenizer vocabulary size.
    #[inline]
    pub fn vocab_size(&self) -> usize {
        self.tokenizer.vocab_size()
    }

    /// Returns a reference to the underlying minimised [`Dfa`].
    #[inline]
    pub fn dfa(&self) -> &Dfa {
        &self.dfa
    }

    /// Returns a reference to the underlying [`TokenizerIndex`].
    #[inline]
    pub fn tokenizer(&self) -> &Arc<TokenizerIndex> {
        &self.tokenizer
    }

    /// Returns the number of DFA states whose bitmasks have been computed and cached so far.
    pub fn cached_states_count(&self) -> usize {
        self.cache
            .iter()
            .filter(|slot| slot.get().is_some())
            .count()
    }

    /// Creates a fresh [`SchemaMatcher`] positioned at the DFA start state.
    pub fn matcher(self: &Arc<Self>) -> SchemaMatcher {
        SchemaMatcher::new(Arc::clone(self))
    }

    /// Returns the cached bitmask for `state`, computing it on first access via
    /// synchronised DFS over the compressed vocabulary prefix trie.
    #[inline]
    pub fn get_or_compute_mask(&self, state: u32) -> &[u64] {
        debug_assert!(state < self.dfa.num_states());
        self.cache[state as usize].get_or_init(|| self.compute_state_mask(state))
    }

    /// Returns the EOS-only bitmask (used after generation finishes on EOS).
    #[inline]
    pub fn eos_only_mask(&self) -> &[u64] {
        &self.eos_only_mask
    }

    /// Serializes this `CompiledGrammar` (DFA + any populated state bitmasks, and optionally
    /// the `TokenizerIndex`) to a compact binary vector (`SMGR0001`).
    pub fn to_bytes(&self, include_tokenizer: bool) -> Vec<u8> {
        let dfa_bytes = self.dfa.to_bytes();
        let tok_bytes = if include_tokenizer {
            Some(self.tokenizer.to_bytes())
        } else {
            None
        };
        let cached_entries: Vec<(u32, &[u64])> = self
            .cache
            .iter()
            .enumerate()
            .filter_map(|(idx, cell)| cell.get().map(|m| (idx as u32, m.as_ref())))
            .collect();

        let cap = 32
            + tok_bytes.as_ref().map_or(0, Vec::len)
            + dfa_bytes.len()
            + cached_entries.len() * (4 + self.bitmask_len * 8);
        let mut out = Vec::with_capacity(cap);

        out.extend_from_slice(b"SMGR0001");
        out.push(u8::from(include_tokenizer));
        out.extend_from_slice(&self.tokenizer.fingerprint().to_le_bytes());
        out.extend_from_slice(&(self.bitmask_len as u32).to_le_bytes());
        out.extend_from_slice(&(dfa_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&(cached_entries.len() as u32).to_le_bytes());

        if let Some(tb) = tok_bytes {
            out.extend_from_slice(&(tb.len() as u32).to_le_bytes());
            out.extend_from_slice(&tb);
        }
        out.extend_from_slice(&dfa_bytes);

        for (state_id, mask) in cached_entries {
            out.extend_from_slice(&state_id.to_le_bytes());
            for &word in mask {
                out.extend_from_slice(&word.to_le_bytes());
            }
        }
        out
    }

    /// Saves this `CompiledGrammar` to disk (`SMGR0001`).
    pub fn save(&self, path: impl AsRef<Path>, include_tokenizer: bool) -> Result<(), SchemaError> {
        fs::write(path, self.to_bytes(include_tokenizer))?;
        Ok(())
    }

    /// Loads a `CompiledGrammar` from disk (`SMGR0001`), reusing `tokenizer` if provided.
    pub fn load(
        path: impl AsRef<Path>,
        tokenizer: Option<Arc<TokenizerIndex>>,
    ) -> Result<Self, SchemaError> {
        let data = fs::read(path)?;
        Self::from_bytes(&data, tokenizer)
    }

    /// Deserializes a `CompiledGrammar` from bytes produced by [`CompiledGrammar::to_bytes`].
    pub fn from_bytes(
        data: &[u8],
        tokenizer: Option<Arc<TokenizerIndex>>,
    ) -> Result<Self, SchemaError> {
        const HEADER_LEN: usize = 8 + 1 + 8 + 4 + 4 + 4;
        if data.len() < HEADER_LEN || &data[0..8] != b"SMGR0001" {
            return Err(SchemaError::InvalidSchema(
                "invalid serialized CompiledGrammar header".to_string(),
            ));
        }

        let has_tok = data[8] != 0;
        let tok_fp = u64::from_le_bytes(data[9..17].try_into().unwrap());
        let bitmask_len = u32::from_le_bytes(data[17..21].try_into().unwrap()) as usize;
        let dfa_len = u32::from_le_bytes(data[21..25].try_into().unwrap()) as usize;
        let cached_count = u32::from_le_bytes(data[25..29].try_into().unwrap()) as usize;

        let mut cursor = HEADER_LEN;
        let tok_arc = if has_tok {
            if cursor + 4 > data.len() {
                return Err(SchemaError::InvalidSchema(
                    "unexpected EOF reading embedded tokenizer length".to_string(),
                ));
            }
            let tok_len = u32::from_le_bytes(data[cursor..cursor + 4].try_into().unwrap()) as usize;
            cursor += 4;
            if cursor
                .checked_add(tok_len)
                .is_none_or(|end| end > data.len())
            {
                return Err(SchemaError::InvalidSchema(
                    "corrupted embedded tokenizer length".to_string(),
                ));
            }
            let tok_slice = &data[cursor..cursor + tok_len];
            cursor += tok_len;
            match tokenizer {
                Some(t) => {
                    if t.fingerprint() != tok_fp {
                        return Err(SchemaError::InvalidSchema(
                            "supplied TokenizerIndex fingerprint does not match grammar"
                                .to_string(),
                        ));
                    }
                    t
                }
                None => Arc::new(TokenizerIndex::from_bytes(tok_slice)?),
            }
        } else {
            let t = tokenizer.ok_or_else(|| {
                SchemaError::InvalidSchema(
                    "grammar file does not embed a tokenizer; pass a TokenizerIndex".to_string(),
                )
            })?;
            if t.fingerprint() != tok_fp {
                return Err(SchemaError::InvalidSchema(
                    "supplied TokenizerIndex fingerprint does not match grammar".to_string(),
                ));
            }
            t
        };

        if tok_arc.bitmask_len() != bitmask_len {
            return Err(SchemaError::InvalidSchema(
                "bitmask_len mismatch with TokenizerIndex".to_string(),
            ));
        }

        if cursor
            .checked_add(dfa_len)
            .is_none_or(|end| end > data.len())
        {
            return Err(SchemaError::InvalidSchema(
                "corrupted DFA payload length in serialized grammar".to_string(),
            ));
        }
        let dfa = Dfa::from_bytes(&data[cursor..cursor + dfa_len])?;
        cursor += dfa_len;

        let entry_bytes =
            4usize
                .checked_add(bitmask_len.checked_mul(8).ok_or_else(|| {
                    SchemaError::InvalidSchema("bitmask size overflow".to_string())
                })?)
                .ok_or_else(|| SchemaError::InvalidSchema("entry size overflow".to_string()))?;
        let cached_total = cached_count
            .checked_mul(entry_bytes)
            .ok_or_else(|| SchemaError::InvalidSchema("cached masks size overflow".to_string()))?;
        if cursor.checked_add(cached_total) != Some(data.len()) {
            return Err(SchemaError::InvalidSchema(
                "corrupted cached bitmask section length".to_string(),
            ));
        }

        let grammar = Self::new(dfa, tok_arc);
        let num_states = grammar.dfa.num_states();
        for _ in 0..cached_count {
            let state_id = u32::from_le_bytes(data[cursor..cursor + 4].try_into().unwrap());
            cursor += 4;
            if state_id >= num_states {
                return Err(SchemaError::InvalidSchema(
                    "cached state_id out of bounds in serialized grammar".to_string(),
                ));
            }
            let mut mask = Vec::with_capacity(bitmask_len);
            for _ in 0..bitmask_len {
                mask.push(u64::from_le_bytes(
                    data[cursor..cursor + 8].try_into().unwrap(),
                ));
                cursor += 8;
            }
            let _ = grammar.cache[state_id as usize].set(mask.into_boxed_slice());
        }

        Ok(grammar)
    }

    fn compute_state_mask(&self, start_state: u32) -> Box<[u64]> {
        let mut mask = vec![0u64; self.bitmask_len];
        let dfa = &self.dfa;
        let trie = self.tokenizer.trie();

        // Allow EOS iff the current DFA state is an accepting state.
        if dfa.is_accepting(start_state) {
            for &eos_id in self.tokenizer.eos_token_ids() {
                let idx = eos_id as usize;
                if idx < self.tokenizer.vocab_size() {
                    mask[idx >> 6] |= 1u64 << (idx & 63);
                }
            }
        }

        if trie.nodes.is_empty() {
            return mask.into_boxed_slice();
        }

        let mark_node_tokens = |node: &crate::tokenizer::TrieNode, mask: &mut [u64]| {
            if node.tokens_len == 0 {
                return;
            }
            if node.tokens_len == 1 && node.num_children == 0 {
                let idx = node.tokens_start as usize;
                mask[idx >> 6] |= 1u64 << (idx & 63);
            } else {
                let t_start = node.tokens_start as usize;
                let t_end = t_start + node.tokens_len as usize;
                for &tok_id in &trie.terminal_tokens[t_start..t_end] {
                    let idx = tok_id as usize;
                    mask[idx >> 6] |= 1u64 << (idx & 63);
                }
            }
        };

        let mark_subtree_tokens = |node: &crate::tokenizer::TrieNode, mask: &mut [u64]| {
            let t_start = node.tokens_start as usize;
            let t_end = node.subtree_tokens_end as usize;
            for &tok_id in &trie.terminal_tokens[t_start..t_end] {
                let idx = tok_id as usize;
                mask[idx >> 6] |= 1u64 << (idx & 63);
            }
        };

        // Start from root (`node 0`) using bitwise intersection of `root_child_mask` and
        // `dfa.valid_bytes_mask(start_state)` to prune 90%+ of invalid root branches in O(1).
        let mut stack: Vec<(u32, u32)> = Vec::with_capacity(64);
        let valid_root = dfa.valid_bytes_mask(start_state);
        let root_row = dfa.row(start_state);
        for (word_idx, &vr_word) in valid_root.iter().enumerate() {
            let mut active = trie.root_child_mask[word_idx] & vr_word;
            while active != 0 {
                let bit = active.trailing_zeros() as usize;
                active &= active - 1;
                let first_byte = (word_idx * 64 + bit) as u8;
                let child_idx = trie.root_child_by_byte[first_byte as usize];
                let child = &trie.nodes[child_idx as usize];
                let mut next_d = root_row[first_byte as usize];
                if child.edge_len > 1 {
                    let e_start = child.edge_offset as usize;
                    let e_end = e_start + child.edge_len as usize;
                    for &eb in &trie.edge_bytes[e_start + 1..e_end] {
                        next_d = dfa.step_unchecked_state(next_d, eb);
                        if next_d == DEAD_STATE {
                            break;
                        }
                    }
                }
                if next_d != DEAD_STATE {
                    if child.num_children == 0 {
                        mark_node_tokens(child, &mut mask);
                    } else if (child.subtree_summary & !dfa.self_loop_summary(next_d)) == 0 {
                        mark_subtree_tokens(child, &mut mask);
                    } else {
                        stack.push((child_idx, next_d));
                    }
                }
            }
        }

        // Depth-first walk of remaining active internal subtrees (leaf nodes and pure self-loop subtrees handled inline).
        while let Some((node_idx, d_state)) = stack.pop() {
            let node = &trie.nodes[node_idx as usize];
            mark_node_tokens(node, &mut mask);

            let c_start = node.children_start as usize;
            let c_end = c_start + node.num_children as usize;
            let row = dfa.row(d_state);
            let self_loop = dfa.self_loop_summary(d_state);
            for (offset, child) in trie.nodes[c_start..c_end].iter().enumerate() {
                let mut next_d = row[child.first_byte as usize];
                if next_d == DEAD_STATE {
                    continue;
                }
                if child.edge_len > 1 {
                    let e_start = child.edge_offset as usize;
                    let e_end = e_start + child.edge_len as usize;
                    for &eb in &trie.edge_bytes[e_start + 1..e_end] {
                        next_d = dfa.step_unchecked_state(next_d, eb);
                        if next_d == DEAD_STATE {
                            break;
                        }
                    }
                    if next_d == DEAD_STATE {
                        continue;
                    }
                }
                if child.num_children == 0 {
                    mark_node_tokens(child, &mut mask);
                } else {
                    let next_loop = if next_d == d_state {
                        self_loop
                    } else {
                        dfa.self_loop_summary(next_d)
                    };
                    if (child.subtree_summary & !next_loop) == 0 {
                        mark_subtree_tokens(child, &mut mask);
                    } else {
                        stack.push(((c_start + offset) as u32, next_d));
                    }
                }
            }
        }

        mask.into_boxed_slice()
    }
}

/// Stateful per-sequence grammar matcher with zero-allocation hot-path masking.
#[derive(Clone)]
pub struct SchemaMatcher {
    grammar: Arc<CompiledGrammar>,
    current_state: u32,
    finished: bool,
}

impl SchemaMatcher {
    /// Creates a new [`SchemaMatcher`] starting at `grammar.dfa().start_state()`.
    pub fn new(grammar: Arc<CompiledGrammar>) -> Self {
        let current_state = grammar.dfa().start_state();
        Self {
            grammar,
            current_state,
            finished: false,
        }
    }

    /// Advances the matcher by consuming `token_id`.
    ///
    /// Returns [`MatchError`] if `token_id` is out of bounds or invalid in the current state.
    pub fn advance_token(&mut self, token_id: u32) -> Result<(), MatchError> {
        let vocab_size = self.grammar.vocab_size();
        if (token_id as usize) >= vocab_size {
            return Err(MatchError::UnknownToken {
                token_id,
                vocab_size,
            });
        }

        let tokenizer = self.grammar.tokenizer();
        let is_eos = tokenizer.eos_token_ids().contains(&token_id);

        if self.finished {
            if is_eos {
                return Ok(());
            }
            return Err(MatchError::AlreadyFinished { token_id });
        }

        if is_eos {
            if self.grammar.dfa().is_accepting(self.current_state) {
                self.finished = true;
                return Ok(());
            }
            return Err(MatchError::InvalidToken {
                token_id,
                state: self.current_state,
            });
        }

        if tokenizer.is_special(token_id) {
            return Err(MatchError::InvalidToken {
                token_id,
                state: self.current_state,
            });
        }

        let bytes = tokenizer
            .token_bytes(token_id)
            .ok_or(MatchError::UnknownToken {
                token_id,
                vocab_size,
            })?;
        let dfa = self.grammar.dfa();
        let mut next_state = self.current_state;
        for &b in bytes {
            next_state = dfa.step_unchecked_state(next_state, b);
            if next_state == DEAD_STATE {
                return Err(MatchError::InvalidToken {
                    token_id,
                    state: self.current_state,
                });
            }
        }
        self.current_state = next_state;
        Ok(())
    }

    /// Advances the matcher atomically by raw UTF-8/JSON bytes (leaving state unchanged on error).
    pub fn advance_bytes(&mut self, bytes: &[u8]) -> Result<(), MatchError> {
        if self.finished {
            if bytes.is_empty() {
                return Ok(());
            }
            return Err(MatchError::AlreadyFinished { token_id: u32::MAX });
        }
        let dfa = self.grammar.dfa();
        let mut next_state = self.current_state;
        for &b in bytes {
            next_state = dfa.step_unchecked_state(next_state, b);
            if next_state == DEAD_STATE {
                return Err(MatchError::InvalidToken {
                    token_id: u32::MAX,
                    state: self.current_state,
                });
            }
        }
        self.current_state = next_state;
        Ok(())
    }

    /// Peeks the deterministic forced byte span from the current DFA state without mutating state.
    pub fn peek_jump_forward_bytes(
        &self,
        skip_optional_whitespace: bool,
        max_bytes: usize,
    ) -> Vec<u8> {
        if self.finished {
            return Vec::new();
        }
        self.grammar
            .dfa()
            .jump_forward_bytes(self.current_state, skip_optional_whitespace, max_bytes)
            .1
    }

    /// Advances through the deterministic forced byte span from the current DFA state and returns it.
    pub fn jump_forward_bytes(
        &mut self,
        skip_optional_whitespace: bool,
        max_bytes: usize,
    ) -> Vec<u8> {
        if self.finished {
            return Vec::new();
        }
        let (end_state, bytes) = self.grammar.dfa().jump_forward_bytes(
            self.current_state,
            skip_optional_whitespace,
            max_bytes,
        );
        self.current_state = end_state;
        bytes
    }

    /// Advances through the deterministic forced byte span using greedy longest-prefix
    /// non-special tokens from the vocabulary and returns the emitted token IDs.
    pub fn jump_forward_tokens(
        &mut self,
        skip_optional_whitespace: bool,
        max_bytes: usize,
    ) -> Vec<u32> {
        if self.finished {
            return Vec::new();
        }
        let (_, forced) = self.grammar.dfa().jump_forward_bytes(
            self.current_state,
            skip_optional_whitespace,
            max_bytes,
        );
        if forced.is_empty() {
            return Vec::new();
        }

        let tokenizer = Arc::clone(self.grammar.tokenizer());
        let mut tokens = Vec::new();
        let mut pos = 0usize;
        while pos < forced.len() {
            let Some((tid, matched_len)) = tokenizer.longest_prefix_token(&forced[pos..]) else {
                break;
            };
            if self.advance_token(tid).is_err() {
                break;
            }
            tokens.push(tid);
            pos += matched_len;
        }
        tokens
    }

    /// Writes the packed `u64` allowed-token bitmask into `out` with zero heap allocations
    /// on the hot path (once the state's bitmask is cached).
    ///
    /// Panics if `out.len() < self.grammar.bitmask_len()`.
    #[inline]
    pub fn fill_bitmask(&self, out: &mut [u64]) {
        let needed = self.grammar.bitmask_len();
        assert!(
            out.len() >= needed,
            "bitmask output buffer too small: got {}, expected at least {needed}",
            out.len()
        );
        let mask = self.current_bitmask();
        out[..needed].copy_from_slice(mask);
        if out.len() > needed {
            out[needed..].fill(0);
        }
    }

    /// Applies the grammar mask directly in-place to `logits`, setting all disallowed
    /// token logits to `f32::NEG_INFINITY` with zero heap allocations on the hot path.
    ///
    /// Any trailing logits beyond `vocab_size` (common in padded LLM heads such as Qwen2.5)
    /// are also masked to `f32::NEG_INFINITY`.
    #[inline]
    pub fn apply_logits_mask(&self, logits: &mut [f32]) {
        let mask = self.current_bitmask();
        let vocab_size = self.grammar.vocab_size();
        let active_len = logits.len().min(vocab_size);
        let full_words = active_len / 64;
        let rem_bits = active_len % 64;

        for (w_idx, &word) in mask[..full_words].iter().enumerate() {
            let base = w_idx * 64;
            if word == u64::MAX {
                continue;
            }
            if word == 0 {
                logits[base..base + 64].fill(f32::NEG_INFINITY);
                continue;
            }
            let mut inv = !word;
            while inv != 0 {
                let bit = inv.trailing_zeros() as usize;
                logits[base + bit] = f32::NEG_INFINITY;
                inv &= inv - 1;
            }
        }

        if rem_bits > 0 {
            let base = full_words * 64;
            let word = mask[full_words];
            let valid_tail_mask = (1u64 << rem_bits) - 1;
            let mut inv = (!word) & valid_tail_mask;
            while inv != 0 {
                let bit = inv.trailing_zeros() as usize;
                logits[base + bit] = f32::NEG_INFINITY;
                inv &= inv - 1;
            }
        }

        if logits.len() > vocab_size {
            logits[vocab_size..].fill(f32::NEG_INFINITY);
        }
    }

    /// Returns a slice to the active cached bitmask without copying.
    #[inline]
    pub fn current_bitmask(&self) -> &[u64] {
        if self.finished {
            self.grammar.eos_only_mask()
        } else {
            self.grammar.get_or_compute_mask(self.current_state)
        }
    }

    /// Returns `true` if the current DFA state is an accepting JSON state (or EOS was consumed).
    #[inline]
    pub fn is_complete(&self) -> bool {
        self.finished || self.grammar.dfa().is_accepting(self.current_state)
    }

    /// Returns `true` if an EOS token has already been consumed.
    #[inline]
    pub fn is_finished(&self) -> bool {
        self.finished
    }

    /// Returns the current DFA state ID.
    #[inline]
    pub fn current_state(&self) -> u32 {
        self.current_state
    }

    /// Returns a reference to the underlying [`CompiledGrammar`].
    #[inline]
    pub fn grammar(&self) -> &Arc<CompiledGrammar> {
        &self.grammar
    }

    /// Resets the matcher back to the DFA start state.
    #[inline]
    pub fn reset(&mut self) {
        self.current_state = self.grammar.dfa().start_state();
        self.finished = false;
    }
}
