//! Hugging Face `tokenizer.json` loader and compressed byte-level vocabulary prefix trie.

use std::fs;
use std::hash::{Hash, Hasher};
use std::path::Path;

use rustc_hash::{FxHashMap, FxHashSet, FxHasher};
use serde_json::Value;

use crate::byteset::BYTE_TO_SUMMARY_BUCKET;
use crate::error::TokenizerError;

/// A node in the compressed byte-level radix prefix trie.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct TrieNode {
    /// Bit `k` is set iff some descendant edge byte falls in summary bucket `k`.
    pub subtree_summary: u64,
    pub edge_offset: u32,
    pub children_start: u32,
    pub tokens_start: u32,
    pub subtree_tokens_end: u32,
    pub edge_len: u16,
    pub num_children: u16,
    pub tokens_len: u16,
    pub first_byte: u8,
    pub _pad: u8,
}

/// Compressed byte-level radix prefix trie over the non-special vocabulary.
#[derive(Clone, Debug)]
pub(crate) struct TokenTrie {
    pub nodes: Vec<TrieNode>,
    pub edge_bytes: Vec<u8>,
    pub terminal_tokens: Vec<u32>,
    /// O(1) lookup from first byte to root's child node index (`u32::MAX` if absent).
    pub root_child_by_byte: [u32; 256],
    /// 256-bit mask of first bytes present at the root of the trie.
    pub root_child_mask: [u64; 4],
}

impl TokenTrie {
    fn build(vocab: &[Vec<u8>], is_special: &[bool]) -> Self {
        let mut entries: Vec<(&[u8], u32)> = Vec::with_capacity(vocab.len());
        for (id, bytes) in vocab.iter().enumerate() {
            if !is_special[id] && !bytes.is_empty() {
                entries.push((bytes.as_slice(), id as u32));
            }
        }
        entries.sort_unstable_by(|a, b| a.0.cmp(b.0).then(a.1.cmp(&b.1)));

        let mut nodes = Vec::with_capacity(entries.len().saturating_mul(2).max(1));
        let mut edge_bytes = Vec::with_capacity(entries.len().saturating_mul(4));
        let mut terminal_tokens = Vec::with_capacity(entries.len());

        // Root node at index 0.
        nodes.push(TrieNode {
            subtree_summary: 0,
            edge_offset: 0,
            children_start: 0,
            tokens_start: 0,
            subtree_tokens_end: 0,
            edge_len: 0,
            num_children: 0,
            tokens_len: 0,
            first_byte: 0,
            _pad: 0,
        });

        if !entries.is_empty() {
            build_recursive(
                0,
                &entries,
                0,
                &mut nodes,
                &mut edge_bytes,
                &mut terminal_tokens,
            );
        }

        let mut root_child_by_byte = [u32::MAX; 256];
        let mut root_child_mask = [0u64; 4];
        let root = nodes[0];
        let c_start = root.children_start as usize;
        let c_end = c_start + root.num_children as usize;
        for (offset, child) in nodes[c_start..c_end].iter().enumerate() {
            let c_idx = c_start + offset;
            let b = child.first_byte;
            root_child_by_byte[b as usize] = c_idx as u32;
            root_child_mask[(b >> 6) as usize] |= 1u64 << (b & 63);
        }

        Self {
            nodes,
            edge_bytes,
            terminal_tokens,
            root_child_by_byte,
            root_child_mask,
        }
    }
}

fn build_recursive(
    node_idx: usize,
    entries: &[(&[u8], u32)],
    depth: usize,
    nodes: &mut Vec<TrieNode>,
    edge_bytes: &mut Vec<u8>,
    terminal_tokens: &mut Vec<u32>,
) -> u64 {
    // Entries ending exactly at `depth` are sorted at the front.
    let mut split = 0usize;
    while split < entries.len() && entries[split].0.len() == depth {
        split += 1;
    }

    let subtree_start = terminal_tokens.len() as u32;
    if split == 1 {
        // Store subtree start in `tokens_start`? No, keep `terminal_tokens` contiguous for BOTH!
        // Push into `terminal_tokens` so `[subtree_start..subtree_tokens_end]` covers the entire subtree,
        // and `tokens_len == 1` still reads `tokens_start` as the single token ID directly when `num_children == 0`
        // OR `terminal_tokens[subtree_start]` when `num_children > 0`!
        terminal_tokens.push(entries[0].1);
        nodes[node_idx].tokens_start = subtree_start;
        nodes[node_idx].tokens_len = 1;
    } else if split > 1 {
        for &(_, tok_id) in &entries[..split] {
            terminal_tokens.push(tok_id);
        }
        nodes[node_idx].tokens_start = subtree_start;
        nodes[node_idx].tokens_len = u16::try_from(split).unwrap_or(u16::MAX);
    } else {
        nodes[node_idx].tokens_start = subtree_start;
    }

    let rest = &entries[split..];
    if rest.is_empty() {
        nodes[node_idx].subtree_tokens_end = terminal_tokens.len() as u32;
        if split == 1 {
            // Fast-path inline token ID for pure leaves.
            nodes[node_idx].tokens_start = entries[0].1;
        }
        return 0;
    }

    // Group contiguous runs by next byte `entries[i].0[depth]`.
    let mut runs: Vec<(usize, usize, usize)> = Vec::new(); // (start, end, lcp)
    let mut i = 0;
    while i < rest.len() {
        let b = rest[i].0[depth];
        let mut j = i + 1;
        while j < rest.len() && rest[j].0[depth] == b {
            j += 1;
        }
        // LCP of a lexicographically sorted run equals the LCP of its first and last element.
        let first_rem = &rest[i].0[depth..];
        let last_rem = &rest[j - 1].0[depth..];
        let max_lcp = first_rem.len().min(last_rem.len()).min(u16::MAX as usize);
        let mut lcp = 1usize;
        while lcp < max_lcp && first_rem[lcp] == last_rem[lcp] {
            lcp += 1;
        }
        runs.push((i, j, lcp));
        i = j;
    }

    // Allocate all children contiguously so `children_start..children_start + num_children` is cache-local.
    let children_start = nodes.len() as u32;
    nodes[node_idx].children_start = children_start;
    nodes[node_idx].num_children = runs.len() as u16;

    for &(r_start, _, lcp) in &runs {
        let edge_slice = &rest[r_start].0[depth..depth + lcp];
        let edge_offset = edge_bytes.len() as u32;
        edge_bytes.extend_from_slice(edge_slice);
        nodes.push(TrieNode {
            subtree_summary: 0,
            edge_offset,
            children_start: 0,
            tokens_start: 0,
            subtree_tokens_end: 0,
            edge_len: lcp as u16,
            num_children: 0,
            tokens_len: 0,
            first_byte: edge_slice[0],
            _pad: 0,
        });
    }

    let mut desc_summary = 0u64;
    for (idx, &(r_start, r_end, lcp)) in runs.iter().enumerate() {
        let child_node_idx = (children_start as usize) + idx;
        let child_edge = &rest[r_start].0[depth..depth + lcp];
        let mut edge_sum = 0u64;
        for &eb in child_edge {
            edge_sum |= 1u64 << BYTE_TO_SUMMARY_BUCKET[eb as usize];
        }
        let child_desc = build_recursive(
            child_node_idx,
            &rest[r_start..r_end],
            depth + lcp,
            nodes,
            edge_bytes,
            terminal_tokens,
        );
        nodes[child_node_idx].subtree_summary = child_desc;
        desc_summary |= edge_sum | child_desc;
    }

    nodes[node_idx].subtree_tokens_end = terminal_tokens.len() as u32;
    desc_summary
}

/// Pre-indexed tokenizer vocabulary and compressed byte-level prefix trie.
#[derive(Clone, Debug)]
pub struct TokenizerIndex {
    vocab: Vec<Vec<u8>>,
    is_special: Vec<bool>,
    eos_token_ids: Vec<u32>,
    trie: TokenTrie,
}

impl TokenizerIndex {
    /// Loads a Hugging Face `tokenizer.json` file from `path`.
    ///
    /// If `eos_token_id` is `None`, attempts to detect the primary EOS token from
    /// standard special token names (`<|im_end|>`, `<|eot_id|>`, `<|end_of_text|>`,
    /// `<|endoftext|>`, `</s>`, `<eos>`).
    pub fn from_file(
        path: impl AsRef<Path>,
        eos_token_id: Option<u32>,
    ) -> Result<Self, TokenizerError> {
        let content = fs::read_to_string(path)?;
        Self::from_json_str(&content, eos_token_id)
    }

    /// Parses a Hugging Face `tokenizer.json` string.
    pub fn from_json_str(json: &str, eos_token_id: Option<u32>) -> Result<Self, TokenizerError> {
        let root: Value = serde_json::from_str(json)?;
        let mode = detect_decode_mode(&root);

        let mut raw_entries: Vec<(u32, String, bool, bool)> = Vec::new(); // (id, text, is_added, is_special)
        let mut max_id = 0u32;
        let mut has_any = false;

        // 1. Parse `model.vocab`
        let model = root
            .get("model")
            .ok_or_else(|| TokenizerError::InvalidFormat("missing `model` field".to_string()))?;
        let vocab_val = model.get("vocab").ok_or_else(|| {
            TokenizerError::InvalidFormat("missing `model.vocab` field".to_string())
        })?;

        match vocab_val {
            Value::Object(map) => {
                raw_entries.reserve(map.len());
                for (tok, id_val) in map {
                    let id = id_val.as_u64().ok_or_else(|| {
                        TokenizerError::InvalidFormat("vocab token ID must be integer".to_string())
                    })? as u32;
                    max_id = max_id.max(id);
                    has_any = true;
                    raw_entries.push((id, tok.clone(), false, false));
                }
            }
            Value::Array(arr) => {
                raw_entries.reserve(arr.len());
                for (idx, item) in arr.iter().enumerate() {
                    let tok = item
                        .as_array()
                        .and_then(|pair| pair.first())
                        .and_then(|s| s.as_str())
                        .ok_or_else(|| {
                            TokenizerError::InvalidFormat(
                                "unigram vocab entry must be [token, score]".to_string(),
                            )
                        })?;
                    let id = idx as u32;
                    max_id = max_id.max(id);
                    has_any = true;
                    raw_entries.push((id, tok.to_string(), false, false));
                }
            }
            _ => {
                return Err(TokenizerError::InvalidFormat(
                    "`model.vocab` must be an object or array".to_string(),
                ));
            }
        }

        // 2. Parse `added_tokens` (may override or extend `model.vocab`)
        let mut added_by_id: FxHashMap<u32, (String, bool)> = FxHashMap::default();
        let mut text_to_id: FxHashMap<String, u32> = FxHashMap::default();
        for (id, tok, _, _) in &raw_entries {
            text_to_id.insert(tok.clone(), *id);
        }

        if let Some(Value::Array(added)) = root.get("added_tokens") {
            for entry in added {
                let id = entry
                    .get("id")
                    .and_then(Value::as_u64)
                    .ok_or_else(|| {
                        TokenizerError::InvalidFormat("added_token missing integer `id`".into())
                    })? as u32;
                let content = entry
                    .get("content")
                    .and_then(Value::as_str)
                    .ok_or_else(|| {
                        TokenizerError::InvalidFormat("added_token missing `content`".into())
                    })?
                    .to_string();
                let special = entry
                    .get("special")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                max_id = max_id.max(id);
                has_any = true;
                text_to_id.insert(content.clone(), id);
                added_by_id.insert(id, (content, special));
            }
        }

        if !has_any {
            return Err(TokenizerError::InvalidFormat(
                "tokenizer vocabulary is empty".to_string(),
            ));
        }

        let vocab_size = (max_id as usize) + 1;
        let mut vocab = vec![Vec::new(); vocab_size];
        let mut is_special = vec![true; vocab_size];

        for (id, tok, _, _) in raw_entries {
            let idx = id as usize;
            if added_by_id.contains_key(&id) {
                continue;
            }
            vocab[idx] = decode_vocab_token(&tok, mode);
            is_special[idx] = false;
        }

        for (id, (content, special)) in added_by_id {
            let idx = id as usize;
            is_special[idx] = special;
            if special {
                vocab[idx].clear();
            } else {
                vocab[idx] = content.into_bytes();
            }
        }

        // Resolve EOS token ID(s).
        let eos_token_ids = match eos_token_id {
            Some(id) => {
                if (id as usize) >= vocab_size {
                    return Err(TokenizerError::InvalidFormat(format!(
                        "eos_token_id {id} out of bounds (vocab_size={vocab_size})"
                    )));
                }
                is_special[id as usize] = true;
                vec![id]
            }
            None => detect_eos_tokens(&text_to_id, &mut is_special),
        };

        let trie = TokenTrie::build(&vocab, &is_special);

        Ok(Self {
            vocab,
            is_special,
            eos_token_ids,
            trie,
        })
    }

    /// Constructs a `TokenizerIndex` directly from raw byte-sequence tokens (useful for testing).
    pub fn from_vocab(
        tokens: Vec<Vec<u8>>,
        eos_token_ids: Vec<u32>,
        special_token_ids: &[u32],
    ) -> Result<Self, TokenizerError> {
        let vocab_size = tokens.len();
        let mut is_special = vec![false; vocab_size];
        for &id in special_token_ids {
            if (id as usize) >= vocab_size {
                return Err(TokenizerError::InvalidFormat(format!(
                    "special_token_id {id} out of bounds (vocab_size={vocab_size})"
                )));
            }
            is_special[id as usize] = true;
        }
        for &eos in &eos_token_ids {
            if (eos as usize) >= vocab_size {
                return Err(TokenizerError::InvalidFormat(format!(
                    "eos_token_id {eos} out of bounds (vocab_size={vocab_size})"
                )));
            }
            is_special[eos as usize] = true;
        }
        let trie = TokenTrie::build(&tokens, &is_special);
        Ok(Self {
            vocab: tokens,
            is_special,
            eos_token_ids,
            trie,
        })
    }

    /// Returns total vocabulary size (`max_token_id + 1`).
    #[inline]
    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    /// Returns the packed `u64` bitmask length needed for this vocabulary (`ceil(vocab_size / 64)`).
    #[inline]
    pub fn bitmask_len(&self) -> usize {
        self.vocab.len().div_ceil(64)
    }

    /// Returns configured EOS token IDs.
    #[inline]
    pub fn eos_token_ids(&self) -> &[u32] {
        &self.eos_token_ids
    }

    /// Returns the primary EOS token ID, if any.
    #[inline]
    pub fn primary_eos_token_id(&self) -> Option<u32> {
        self.eos_token_ids.first().copied()
    }

    /// Returns the decoded UTF-8 byte sequence for `token_id`, or `None` if out of bounds.
    #[inline]
    pub fn token_bytes(&self, token_id: u32) -> Option<&[u8]> {
        self.vocab.get(token_id as usize).map(Vec::as_slice)
    }

    /// Returns `true` if `token_id` is marked as a special token.
    #[inline]
    pub fn is_special(&self, token_id: u32) -> bool {
        self.is_special
            .get(token_id as usize)
            .copied()
            .unwrap_or(true)
    }

    /// Returns the number of compressed nodes in the prefix trie.
    #[inline]
    pub fn num_trie_nodes(&self) -> usize {
        self.trie.nodes.len()
    }

    /// Decodes a sequence of token IDs into raw bytes (ignoring special/EOS tokens).
    pub fn decode_bytes(&self, token_ids: &[u32]) -> Vec<u8> {
        let mut out = Vec::new();
        for &id in token_ids {
            if !self.is_special(id) {
                if let Some(bytes) = self.token_bytes(id) {
                    out.extend_from_slice(bytes);
                }
            }
        }
        out
    }

    /// Finds the longest non-special vocabulary token matching a prefix of `bytes`.
    pub fn longest_prefix_token(&self, bytes: &[u8]) -> Option<(u32, usize)> {
        if bytes.is_empty() || self.trie.nodes.is_empty() {
            return None;
        }
        let trie = &self.trie;
        let mut node_idx = trie.root_child_by_byte[bytes[0] as usize];
        if node_idx == u32::MAX {
            return None;
        }

        let mut pos = 0usize;
        let mut best: Option<(u32, usize)> = None;

        while node_idx != u32::MAX {
            let node = &trie.nodes[node_idx as usize];
            let edge_len = node.edge_len as usize;
            if pos + edge_len > bytes.len() {
                break;
            }
            let e_start = node.edge_offset as usize;
            let edge = &trie.edge_bytes[e_start..e_start + edge_len];
            if &bytes[pos..pos + edge_len] != edge {
                break;
            }
            pos += edge_len;

            if node.tokens_len > 0 {
                let tok_id = if node.tokens_len == 1 && node.num_children == 0 {
                    node.tokens_start
                } else {
                    trie.terminal_tokens[node.tokens_start as usize]
                };
                best = Some((tok_id, pos));
            }

            if pos == bytes.len() || node.num_children == 0 {
                break;
            }

            let c_start = node.children_start as usize;
            let c_end = c_start + node.num_children as usize;
            let children = &trie.nodes[c_start..c_end];
            let next_byte = bytes[pos];
            match children.binary_search_by_key(&next_byte, |c| c.first_byte) {
                Ok(rel_idx) => node_idx = (c_start + rel_idx) as u32,
                Err(_) => break,
            }
        }

        best
    }

    /// Computes a stable 64-bit fingerprint over vocabulary size, EOS IDs, special flags, and token bytes.
    pub fn fingerprint(&self) -> u64 {
        let mut h = FxHasher::default();
        self.vocab.len().hash(&mut h);
        self.eos_token_ids.hash(&mut h);
        self.is_special.hash(&mut h);
        for tok in &self.vocab {
            tok.hash(&mut h);
        }
        h.finish()
    }

    /// Serializes the pre-indexed vocabulary and prefix trie to a compact binary format (`SMTK0001`).
    pub fn to_bytes(&self) -> Vec<u8> {
        let vocab_size = self.vocab.len();
        let total_vocab_bytes: usize = self.vocab.iter().map(Vec::len).sum();
        let nodes_len = self.trie.nodes.len();
        let edge_len = self.trie.edge_bytes.len();
        let term_len = self.trie.terminal_tokens.len();

        let estimated = 64
            + vocab_size * 5
            + total_vocab_bytes
            + self.eos_token_ids.len() * 4
            + nodes_len * 32
            + edge_len
            + term_len * 4
            + 256 * 4
            + 32;
        let mut out = Vec::with_capacity(estimated);

        out.extend_from_slice(b"SMTK0001");
        out.extend_from_slice(&(vocab_size as u32).to_le_bytes());
        out.extend_from_slice(&(self.eos_token_ids.len() as u32).to_le_bytes());
        out.extend_from_slice(&(total_vocab_bytes as u64).to_le_bytes());
        out.extend_from_slice(&(nodes_len as u32).to_le_bytes());
        out.extend_from_slice(&(edge_len as u32).to_le_bytes());
        out.extend_from_slice(&(term_len as u32).to_le_bytes());

        for &eos in &self.eos_token_ids {
            out.extend_from_slice(&eos.to_le_bytes());
        }
        for &sp in &self.is_special {
            out.push(u8::from(sp));
        }
        for tok in &self.vocab {
            out.extend_from_slice(&(tok.len() as u32).to_le_bytes());
        }
        for tok in &self.vocab {
            out.extend_from_slice(tok);
        }

        for node in &self.trie.nodes {
            out.extend_from_slice(&node.subtree_summary.to_le_bytes());
            out.extend_from_slice(&node.edge_offset.to_le_bytes());
            out.extend_from_slice(&node.children_start.to_le_bytes());
            out.extend_from_slice(&node.tokens_start.to_le_bytes());
            out.extend_from_slice(&node.subtree_tokens_end.to_le_bytes());
            out.extend_from_slice(&node.edge_len.to_le_bytes());
            out.extend_from_slice(&node.num_children.to_le_bytes());
            out.extend_from_slice(&node.tokens_len.to_le_bytes());
            out.push(node.first_byte);
            out.push(node._pad);
        }
        out.extend_from_slice(&self.trie.edge_bytes);
        for &tid in &self.trie.terminal_tokens {
            out.extend_from_slice(&tid.to_le_bytes());
        }
        for &rc in &self.trie.root_child_by_byte {
            out.extend_from_slice(&rc.to_le_bytes());
        }
        for &w in &self.trie.root_child_mask {
            out.extend_from_slice(&w.to_le_bytes());
        }

        out
    }

    /// Saves this `TokenizerIndex` to disk using the fast binary `SMTK0001` format.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), TokenizerError> {
        fs::write(path, self.to_bytes())?;
        Ok(())
    }

    /// Loads a `TokenizerIndex` previously saved with [`TokenizerIndex::save`].
    pub fn load(path: impl AsRef<Path>) -> Result<Self, TokenizerError> {
        let data = fs::read(path)?;
        Self::from_bytes(&data)
    }

    /// Deserializes a `TokenizerIndex` from bytes produced by [`TokenizerIndex::to_bytes`].
    pub fn from_bytes(data: &[u8]) -> Result<Self, TokenizerError> {
        const HEADER_LEN: usize = 8 + 4 + 4 + 8 + 4 + 4 + 4;
        if data.len() < HEADER_LEN || &data[0..8] != b"SMTK0001" {
            return Err(TokenizerError::InvalidFormat(
                "invalid serialized TokenizerIndex header".to_string(),
            ));
        }

        let mut cursor = 8usize;
        let read_u32 = |c: &mut usize| -> Result<u32, TokenizerError> {
            if *c + 4 > data.len() {
                return Err(TokenizerError::InvalidFormat(
                    "unexpected EOF in serialized TokenizerIndex".to_string(),
                ));
            }
            let val = u32::from_le_bytes(data[*c..*c + 4].try_into().unwrap());
            *c += 4;
            Ok(val)
        };
        let read_u64 = |c: &mut usize| -> Result<u64, TokenizerError> {
            if *c + 8 > data.len() {
                return Err(TokenizerError::InvalidFormat(
                    "unexpected EOF in serialized TokenizerIndex".to_string(),
                ));
            }
            let val = u64::from_le_bytes(data[*c..*c + 8].try_into().unwrap());
            *c += 8;
            Ok(val)
        };

        let vocab_size = read_u32(&mut cursor)? as usize;
        let eos_len = read_u32(&mut cursor)? as usize;
        let total_vocab_bytes = read_u64(&mut cursor)? as usize;
        let nodes_len = read_u32(&mut cursor)? as usize;
        let edge_len = read_u32(&mut cursor)? as usize;
        let term_len = read_u32(&mut cursor)? as usize;

        if vocab_size == 0 || nodes_len == 0 {
            return Err(TokenizerError::InvalidFormat(
                "serialized TokenizerIndex cannot be empty".to_string(),
            ));
        }

        // Verify total byte length before allocating vectors.
        let expected_body = eos_len
            .checked_mul(4)
            .and_then(|s| s.checked_add(vocab_size))
            .and_then(|s| s.checked_add(vocab_size.checked_mul(4)?))
            .and_then(|s| s.checked_add(total_vocab_bytes))
            .and_then(|s| s.checked_add(nodes_len.checked_mul(32)?))
            .and_then(|s| s.checked_add(edge_len))
            .and_then(|s| s.checked_add(term_len.checked_mul(4)?))
            .and_then(|s| s.checked_add(256 * 4 + 4 * 8))
            .ok_or_else(|| {
                TokenizerError::InvalidFormat("serialized TokenizerIndex size overflow".into())
            })?;
        if HEADER_LEN.checked_add(expected_body) != Some(data.len()) {
            return Err(TokenizerError::InvalidFormat(
                "corrupted serialized TokenizerIndex length".to_string(),
            ));
        }

        let mut eos_token_ids = Vec::with_capacity(eos_len);
        for _ in 0..eos_len {
            let id = read_u32(&mut cursor)?;
            if (id as usize) >= vocab_size {
                return Err(TokenizerError::InvalidFormat(
                    "serialized EOS token ID out of bounds".to_string(),
                ));
            }
            eos_token_ids.push(id);
        }

        let mut is_special = Vec::with_capacity(vocab_size);
        for &b in &data[cursor..cursor + vocab_size] {
            is_special.push(b != 0);
        }
        cursor += vocab_size;

        let mut tok_lens = Vec::with_capacity(vocab_size);
        let mut sum_lens = 0usize;
        for _ in 0..vocab_size {
            let l = read_u32(&mut cursor)? as usize;
            sum_lens = sum_lens.checked_add(l).ok_or_else(|| {
                TokenizerError::InvalidFormat("serialized vocab lengths overflow".into())
            })?;
            tok_lens.push(l);
        }
        if sum_lens != total_vocab_bytes {
            return Err(TokenizerError::InvalidFormat(
                "serialized vocab length mismatch".to_string(),
            ));
        }

        let mut vocab = Vec::with_capacity(vocab_size);
        for l in tok_lens {
            vocab.push(data[cursor..cursor + l].to_vec());
            cursor += l;
        }

        let mut nodes = Vec::with_capacity(nodes_len);
        for _ in 0..nodes_len {
            let chunk = &data[cursor..cursor + 32];
            cursor += 32;
            let node = TrieNode {
                subtree_summary: u64::from_le_bytes(chunk[0..8].try_into().unwrap()),
                edge_offset: u32::from_le_bytes(chunk[8..12].try_into().unwrap()),
                children_start: u32::from_le_bytes(chunk[12..16].try_into().unwrap()),
                tokens_start: u32::from_le_bytes(chunk[16..20].try_into().unwrap()),
                subtree_tokens_end: u32::from_le_bytes(chunk[20..24].try_into().unwrap()),
                edge_len: u16::from_le_bytes(chunk[24..26].try_into().unwrap()),
                num_children: u16::from_le_bytes(chunk[26..28].try_into().unwrap()),
                tokens_len: u16::from_le_bytes(chunk[28..30].try_into().unwrap()),
                first_byte: chunk[30],
                _pad: chunk[31],
            };
            // Validate trie node indices so unchecked/fast indexing during mask computation stays safe.
            if (node.edge_offset as usize).saturating_add(node.edge_len as usize) > edge_len
                || (node.children_start as usize).saturating_add(node.num_children as usize)
                    > nodes_len
                || (node.subtree_tokens_end as usize) > term_len
            {
                return Err(TokenizerError::InvalidFormat(
                    "corrupted trie node offsets".to_string(),
                ));
            }
            if node.tokens_len > 0 {
                if node.tokens_len == 1 && node.num_children == 0 {
                    if (node.tokens_start as usize) >= vocab_size {
                        return Err(TokenizerError::InvalidFormat(
                            "corrupted leaf token ID".to_string(),
                        ));
                    }
                } else if (node.tokens_start as usize).saturating_add(node.tokens_len as usize)
                    > term_len
                {
                    return Err(TokenizerError::InvalidFormat(
                        "corrupted terminal_tokens slice".to_string(),
                    ));
                }
            }
            nodes.push(node);
        }

        let edge_bytes = data[cursor..cursor + edge_len].to_vec();
        cursor += edge_len;

        let mut terminal_tokens = Vec::with_capacity(term_len);
        for _ in 0..term_len {
            let tid = read_u32(&mut cursor)?;
            if (tid as usize) >= vocab_size {
                return Err(TokenizerError::InvalidFormat(
                    "corrupted terminal token ID out of bounds".to_string(),
                ));
            }
            terminal_tokens.push(tid);
        }

        let mut root_child_by_byte = [u32::MAX; 256];
        for slot in &mut root_child_by_byte {
            let rc = read_u32(&mut cursor)?;
            if rc != u32::MAX && (rc as usize) >= nodes_len {
                return Err(TokenizerError::InvalidFormat(
                    "corrupted root_child_by_byte index".to_string(),
                ));
            }
            *slot = rc;
        }

        let mut root_child_mask = [0u64; 4];
        for slot in &mut root_child_mask {
            *slot = read_u64(&mut cursor)?;
        }

        Ok(Self {
            vocab,
            is_special,
            eos_token_ids,
            trie: TokenTrie {
                nodes,
                edge_bytes,
                terminal_tokens,
                root_child_by_byte,
                root_child_mask,
            },
        })
    }

    /// Provides internal access to the compressed trie.
    #[inline]
    pub(crate) fn trie(&self) -> &TokenTrie {
        &self.trie
    }
}

#[derive(Clone, Copy, Debug)]
enum DecodeMode {
    ByteLevel,
    SentencePiece {
        byte_fallback: bool,
        metaspace: bool,
    },
    PlainUtf8,
}

fn detect_decode_mode(root: &Value) -> DecodeMode {
    let mut has_byte_level = false;
    let mut has_byte_fallback = false;
    let mut has_metaspace = false;

    if let Some(dec) = root.get("decoder") {
        scan_component_types(
            dec,
            &mut has_byte_level,
            &mut has_byte_fallback,
            &mut has_metaspace,
        );
    }
    if let Some(pre) = root.get("pre_tokenizer") {
        scan_component_types(
            pre,
            &mut has_byte_level,
            &mut has_byte_fallback,
            &mut has_metaspace,
        );
    }
    if root
        .get("model")
        .and_then(|m| m.get("byte_fallback"))
        .and_then(Value::as_bool)
        == Some(true)
    {
        has_byte_fallback = true;
    }

    if has_byte_level {
        DecodeMode::ByteLevel
    } else if has_byte_fallback || has_metaspace {
        DecodeMode::SentencePiece {
            byte_fallback: has_byte_fallback,
            metaspace: has_metaspace,
        }
    } else {
        DecodeMode::PlainUtf8
    }
}

fn scan_component_types(
    val: &Value,
    has_byte_level: &mut bool,
    has_byte_fallback: &mut bool,
    has_metaspace: &mut bool,
) {
    if let Some(ty) = val.get("type").and_then(Value::as_str) {
        match ty {
            "ByteLevel" => *has_byte_level = true,
            "ByteFallback" => *has_byte_fallback = true,
            "Metaspace" => *has_metaspace = true,
            _ => {}
        }
    }
    for key in ["decoders", "pretokenizers"] {
        if let Some(Value::Array(arr)) = val.get(key) {
            for item in arr {
                scan_component_types(item, has_byte_level, has_byte_fallback, has_metaspace);
            }
        }
    }
}

fn detect_eos_tokens(text_to_id: &FxHashMap<String, u32>, is_special: &mut [bool]) -> Vec<u32> {
    const CANDIDATES: &[&str] = &[
        "<|im_end|>",
        "<|eot_id|>",
        "<|end_of_text|>",
        "<|endoftext|>",
        "</s>",
        "<eos>",
        "<|end|>",
    ];
    let mut seen = FxHashSet::default();
    let mut out = Vec::new();
    for &cand in CANDIDATES {
        if let Some(&id) = text_to_id.get(cand) {
            if seen.insert(id) {
                is_special[id as usize] = true;
                out.push(id);
                break;
            }
        }
    }
    out
}

/// Builds the exact inverse GPT-2 `bytes_to_unicode()` lookup table for chars `U+0000..=U+0143`.
const fn build_gpt2_unicode_to_byte() -> [u16; 324] {
    let mut table = [u16::MAX; 324];
    let mut bs = [0u8; 256];
    let mut count = 0usize;

    let mut b = 0u16;
    while b < 256 {
        let keep = (b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
        if keep {
            bs[count] = b as u8;
            table[b as usize] = b;
            count += 1;
        }
        b += 1;
    }

    let mut n = 0usize;
    let mut b2 = 0u16;
    while b2 < 256 {
        let keep = (b2 >= 0x21 && b2 <= 0x7E) || (b2 >= 0xA1 && b2 <= 0xAC) || (b2 >= 0xAE && b2 <= 0xFF);
        if !keep {
            let codepoint = 256 + n;
            table[codepoint] = b2;
            n += 1;
        }
        b2 += 1;
    }
    let _ = bs;
    table
}

static GPT2_UNICODE_TO_BYTE: [u16; 324] = build_gpt2_unicode_to_byte();

/// Decodes a GPT-2 / Llama-3 / Qwen2.5 byte-level BPE token string into raw bytes.
pub fn decode_gpt2_byte_level(token: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(token.len());
    let mut buf = [0u8; 4];
    for ch in token.chars() {
        let cp = ch as usize;
        if cp < GPT2_UNICODE_TO_BYTE.len() {
            let mapped = GPT2_UNICODE_TO_BYTE[cp];
            if mapped != u16::MAX {
                out.push(mapped as u8);
                continue;
            }
        }
        out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
    }
    out
}

fn decode_vocab_token(tok: &str, mode: DecodeMode) -> Vec<u8> {
    match mode {
        DecodeMode::ByteLevel => decode_gpt2_byte_level(tok),
        DecodeMode::SentencePiece {
            byte_fallback,
            metaspace,
        } => {
            if byte_fallback && tok.len() == 6 && tok.starts_with("<0x") && tok.ends_with('>') {
                if let Ok(b) = u8::from_str_radix(&tok[3..5], 16) {
                    return vec![b];
                }
            }
            if metaspace && tok.contains('\u{2581}') {
                return tok.replace('\u{2581}', " ").into_bytes();
            }
            tok.as_bytes().to_vec()
        }
        DecodeMode::PlainUtf8 => tok.as_bytes().to_vec(),
    }
}
