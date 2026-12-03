//! Pure-Rust inference sampler adapters for `candle`, `mistral.rs`, and custom decoding loops.

use crate::error::MatchError;
use crate::grammar::SchemaMatcher;

/// Common trait for stateful grammar-constrained logit maskers in pure-Rust LLM runtimes.
pub trait LogitsConstraint {
    /// Applies the grammar mask in-place onto a slice of float32 logits (`-inf` for disallowed tokens).
    fn mask_logits_f32(&self, logits: &mut [f32]);

    /// Advances the constraint state by consuming `token_id`.
    fn advance(&mut self, token_id: u32) -> Result<(), MatchError>;

    /// Returns `true` if generation can terminate on EOS or has already finished.
    fn is_complete(&self) -> bool;

    /// Returns `true` if an EOS token has already terminated generation.
    fn is_finished(&self) -> bool;

    /// Emits and consumes any deterministic forced token sequence from the current state.
    fn jump_forward(&mut self) -> Vec<u32>;
}

impl LogitsConstraint for SchemaMatcher {
    #[inline]
    fn mask_logits_f32(&self, logits: &mut [f32]) {
        self.apply_logits_mask(logits);
    }

    #[inline]
    fn advance(&mut self, token_id: u32) -> Result<(), MatchError> {
        self.advance_token(token_id)
    }

    #[inline]
    fn is_complete(&self) -> bool {
        SchemaMatcher::is_complete(self)
    }

    #[inline]
    fn is_finished(&self) -> bool {
        SchemaMatcher::is_finished(self)
    }

    #[inline]
    fn jump_forward(&mut self) -> Vec<u32> {
        self.jump_forward_tokens(true, 4096)
    }
}

impl SchemaMatcher {
    /// Returns `true` if `token_id` is allowed in the current matcher state.
    #[inline]
    pub fn is_token_allowed(&self, token_id: u32) -> bool {
        let idx = token_id as usize;
        if idx >= self.grammar().vocab_size() {
            return false;
        }
        let mask = self.current_bitmask();
        (mask[idx >> 6] & (1u64 << (idx & 63))) != 0
    }

    /// Populates `out` with all currently allowed token IDs (reusing `out`'s capacity).
    pub fn allowed_tokens(&self, out: &mut Vec<u32>) {
        out.clear();
        let vocab_size = self.grammar().vocab_size();
        let mask = self.current_bitmask();
        for (w_idx, &word) in mask.iter().enumerate() {
            let mut w = word;
            while w != 0 {
                let bit = w.trailing_zeros() as usize;
                let tid = w_idx * 64 + bit;
                if tid < vocab_size {
                    out.push(tid as u32);
                }
                w &= w - 1;
            }
        }
    }

    /// Applies the grammar mask in-place onto `f64` logits (zero heap allocations).
    #[inline]
    pub fn apply_logits_mask_f64(&self, logits: &mut [f64]) {
        let mask = self.current_bitmask();
        let vocab_size = self.grammar().vocab_size();
        let active_len = logits.len().min(vocab_size);
        let full_words = active_len / 64;
        let rem_bits = active_len % 64;

        for (w_idx, &word) in mask[..full_words].iter().enumerate() {
            let base = w_idx * 64;
            if word == u64::MAX {
                continue;
            }
            if word == 0 {
                logits[base..base + 64].fill(f64::NEG_INFINITY);
                continue;
            }
            let mut inv = !word;
            while inv != 0 {
                let bit = inv.trailing_zeros() as usize;
                logits[base + bit] = f64::NEG_INFINITY;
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
                logits[base + bit] = f64::NEG_INFINITY;
                inv &= inv - 1;
            }
        }

        if logits.len() > vocab_size {
            logits[vocab_size..].fill(f64::NEG_INFINITY);
        }
    }

    /// Masks an arbitrary sparse candidate list `(token_ids[i], logits[i])` in-place
    /// (useful for `llama.cpp` token-data arrays or top-k candidate sets).
    #[inline]
    pub fn apply_sparse_logits_mask_f32(&self, token_ids: &[u32], logits: &mut [f32]) {
        debug_assert_eq!(token_ids.len(), logits.len());
        let mask = self.current_bitmask();
        let vocab_size = self.grammar().vocab_size();
        for (&tid, logit) in token_ids.iter().zip(logits.iter_mut()) {
            let idx = tid as usize;
            if idx >= vocab_size || (mask[idx >> 6] & (1u64 << (idx & 63))) == 0 {
                *logit = f32::NEG_INFINITY;
            }
        }
    }

    /// Returns the highest-logit allowed token ID without mutating `logits`.
    pub fn sample_greedy(&self, logits: &[f32]) -> Option<u32> {
        let mask = self.current_bitmask();
        let active_len = logits.len().min(self.grammar().vocab_size());
        let mut best_id: Option<u32> = None;
        let mut best_val = f32::NEG_INFINITY;

        for (w_idx, &word) in mask.iter().enumerate() {
            let base = w_idx * 64;
            if base >= active_len {
                break;
            }
            let mut w = word;
            while w != 0 {
                let bit = w.trailing_zeros() as usize;
                let idx = base + bit;
                if idx >= active_len {
                    break;
                }
                let val = logits[idx];
                if best_id.is_none() || val > best_val {
                    best_val = val;
                    best_id = Some(idx as u32);
                }
                w &= w - 1;
            }
        }
        best_id
    }
}
