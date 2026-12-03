//! Subset construction, co-reachable pruning, Hopcroft minimisation, and flat DFA representation.

use std::collections::VecDeque;
use std::hash::{Hash, Hasher};

use rustc_hash::{FxHashMap, FxHashSet, FxHasher};

use crate::byteset::{compute_minterms, ByteSet, BYTE_TO_SUMMARY_BUCKET};
use crate::error::SchemaError;
use crate::nfa::Nfa;
use crate::schema::CompileOptions;

/// Sentinel state ID representing an invalid / non-accepting dead transition.
pub const DEAD_STATE: u32 = u32::MAX;

/// Minimised, cache-friendly byte-level Deterministic Finite Automaton.
///
/// Live states are indexed `0..num_states`, with `start_state() == 0`.
/// Transitions to rejected bytes map to [`DEAD_STATE`]. Every live state is
/// both reachable from `0` and co-reachable to at least one accepting state.
#[derive(Clone, Debug)]
pub struct Dfa {
    num_states: u32,
    start_state: u32,
    /// Flat `num_states * 256` transition table for `O(1)` byte lookup.
    transitions: Vec<u32>,
    /// Packed `u64` bitset of accepting states (`ceil(num_states / 64)` words).
    accepting: Vec<u64>,
    /// Per-state 256-bit mask of bytes with non-dead transitions (`num_states * 4` words).
    valid_bytes: Vec<u64>,
    /// Per-state 64-bit summary mask where bit `k` is 1 iff EVERY byte in summary bucket `k`
    /// transitions back to `state` itself (`step(state, b) == state`).
    self_loop_summary: Vec<u64>,
}

impl Dfa {
    /// Returns the number of live DFA states.
    #[inline]
    pub const fn num_states(&self) -> u32 {
        self.num_states
    }

    /// Returns the start state ID (always `0`).
    #[inline]
    pub const fn start_state(&self) -> u32 {
        self.start_state
    }

    /// Performs an `O(1)` transition from `state` on `byte`.
    ///
    /// Returns [`DEAD_STATE`] if `byte` is disallowed or `state == DEAD_STATE`.
    #[inline]
    pub fn step(&self, state: u32, byte: u8) -> u32 {
        if state >= self.num_states {
            return DEAD_STATE;
        }
        // SAFETY: `state < self.num_states` and `transitions.len() == num_states * 256`.
        unsafe {
            *self
                .transitions
                .get_unchecked(((state as usize) << 8) | (byte as usize))
        }
    }

    /// Performs an `O(1)` transition assuming `state < self.num_states`.
    #[inline]
    pub fn step_unchecked_state(&self, state: u32, byte: u8) -> u32 {
        debug_assert!(state < self.num_states);
        // SAFETY: caller guarantees `state < self.num_states`.
        unsafe {
            *self
                .transitions
                .get_unchecked(((state as usize) << 8) | (byte as usize))
        }
    }

    /// Returns `true` if `state` is an accepting state.
    #[inline]
    pub fn is_accepting(&self, state: u32) -> bool {
        if state >= self.num_states {
            return false;
        }
        let word = (state >> 6) as usize;
        let bit = state & 63;
        (self.accepting[word] & (1u64 << bit)) != 0
    }

    /// Returns the `[u64; 4]` bitmask of allowed outgoing bytes from `state`.
    #[inline]
    pub fn valid_bytes_mask(&self, state: u32) -> [u64; 4] {
        if state >= self.num_states {
            return [0; 4];
        }
        let base = (state as usize) * 4;
        [
            self.valid_bytes[base],
            self.valid_bytes[base + 1],
            self.valid_bytes[base + 2],
            self.valid_bytes[base + 3],
        ]
    }

    /// Returns the raw 256-entry transition row slice for `state`.
    #[inline]
    pub fn row(&self, state: u32) -> &[u32] {
        let base = (state as usize) << 8;
        &self.transitions[base..base + 256]
    }

    /// Returns the 64-bit self-loop summary mask for `state`.
    #[inline]
    pub fn self_loop_summary(&self, state: u32) -> u64 {
        debug_assert!(state < self.num_states);
        // SAFETY: caller guarantees `state < self.num_states`.
        unsafe { *self.self_loop_summary.get_unchecked(state as usize) }
    }

    /// Checks whether the entire byte slice `input` is accepted by this DFA.
    pub fn accepts_bytes(&self, input: &[u8]) -> bool {
        let mut state = self.start_state;
        for &b in input {
            state = self.step_unchecked_state(state, b);
            if state == DEAD_STATE {
                return false;
            }
        }
        self.is_accepting(state)
    }

    /// Checks whether the UTF-8 string `input` is accepted by this DFA.
    #[inline]
    pub fn accepts_str(&self, input: &str) -> bool {
        self.accepts_bytes(input.as_bytes())
    }

    /// Computes the intersection DFA of `self` and `other`, returning `Ok(None)` if the
    /// intersection language is empty.
    pub fn try_intersect(
        &self,
        other: &Self,
        max_states: usize,
    ) -> Result<Option<Self>, SchemaError> {
        let mut pair_map: FxHashMap<(u32, u32), u32> = FxHashMap::default();
        let mut queue: VecDeque<(u32, u32)> = VecDeque::new();
        let mut transitions: Vec<u32> = Vec::new();
        let mut accepting: Vec<bool> = Vec::new();

        let start = (self.start_state, other.start_state);
        pair_map.insert(start, 0);
        accepting.push(self.is_accepting(start.0) && other.is_accepting(start.1));
        transitions.resize(256, DEAD_STATE);
        queue.push_back(start);

        while let Some((sa, sb)) = queue.pop_front() {
            let cur_id = pair_map[&(sa, sb)] as usize;
            let row_a = self.row(sa);
            let row_b = other.row(sb);
            let vb_a = self.valid_bytes_mask(sa);
            let vb_b = other.valid_bytes_mask(sb);

            for w in 0..4 {
                let mut active = vb_a[w] & vb_b[w];
                while active != 0 {
                    let bit = active.trailing_zeros() as usize;
                    active &= active - 1;
                    let byte = w * 64 + bit;
                    let na = row_a[byte];
                    let nb = row_b[byte];
                    debug_assert!(na != DEAD_STATE && nb != DEAD_STATE);
                    let next_pair = (na, nb);
                    let next_id = if let Some(&id) = pair_map.get(&next_pair) {
                        id
                    } else {
                        let id = accepting.len();
                        if id >= max_states {
                            return Err(SchemaError::StateBudgetExceeded { limit: max_states });
                        }
                        pair_map.insert(next_pair, id as u32);
                        accepting.push(self.is_accepting(na) && other.is_accepting(nb));
                        transitions.resize((id + 1) * 256, DEAD_STATE);
                        queue.push_back(next_pair);
                        id as u32
                    };
                    transitions[cur_id * 256 + byte] = next_id;
                }
            }
        }

        let raw = RawDfa {
            num_states: accepting.len(),
            transitions,
            accepting,
        };
        match try_prune_dead_states(raw) {
            Some(live) => Ok(Some(hopcroft_minimise(live))),
            None => Ok(None),
        }
    }

    /// Computes the intersection DFA of `self` and `other`, returning
    /// [`SchemaError::Unsatisfiable`] if no shared accepting string exists.
    pub fn intersect(&self, other: &Self, max_states: usize) -> Result<Self, SchemaError> {
        self.try_intersect(other, max_states)?.ok_or_else(|| {
            SchemaError::Unsatisfiable("DFA intersection admits no valid JSON strings".to_string())
        })
    }

    /// Walks deterministic non-accepting transitions from `start_state`, returning `(end_state, bytes)`.
    ///
    /// When `skip_optional_whitespace` is `true`, optional RFC 8259 whitespace self-loops
    /// (`step(s, ws) == s`) do not count as branching when only one non-whitespace byte exits `s`,
    /// and a single canonical space `' '` is emitted after `:` or `,` before the forced byte.
    pub fn jump_forward_bytes(
        &self,
        start_state: u32,
        skip_optional_whitespace: bool,
        max_bytes: usize,
    ) -> (u32, Vec<u8>) {
        if start_state >= self.num_states || max_bytes == 0 {
            return (start_state, Vec::new());
        }
        let mut s = start_state;
        let mut out = Vec::new();
        let mut visited = FxHashSet::default();
        visited.insert(s);

        while out.len() < max_bytes {
            if self.is_accepting(s) {
                break;
            }
            let vb = self.valid_bytes_mask(s);
            let row = self.row(s);
            let mut has_ws_loop = false;
            let mut has_space_loop = false;
            let mut forced: Option<(u8, u32)> = None;
            let mut ambiguous = false;

            'word_loop: for (w_idx, &word) in vb.iter().enumerate() {
                let mut active = word;
                while active != 0 {
                    let bit = active.trailing_zeros() as usize;
                    active &= active - 1;
                    let b = (w_idx * 64 + bit) as u8;
                    let next = row[b as usize];
                    if matches!(b, b' ' | b'\t' | b'\n' | b'\r') && next == s {
                        has_ws_loop = true;
                        if b == b' ' {
                            has_space_loop = true;
                        }
                    } else if forced.is_some() {
                        ambiguous = true;
                        break 'word_loop;
                    } else {
                        forced = Some((b, next));
                    }
                }
            }

            if ambiguous {
                break;
            }
            let Some((b_forced, next_s)) = forced else {
                break;
            };
            if has_ws_loop && !skip_optional_whitespace {
                break;
            }
            if next_s == s || !visited.insert(next_s) {
                break;
            }

            if has_space_loop
                && matches!(out.last().copied(), Some(b':') | Some(b','))
                && !matches!(b_forced, b'}' | b']')
            {
                if out.len() + 2 > max_bytes {
                    break;
                }
                out.push(b' ');
            }
            out.push(b_forced);
            s = next_s;
        }

        (s, out)
    }

    /// Reconstructs a `Dfa` from raw transitions and accepting flags, recomputing metadata.
    pub(crate) fn from_raw_parts(
        num_states: usize,
        transitions: Vec<u32>,
        accepting_bools: &[bool],
    ) -> Result<Self, SchemaError> {
        if num_states == 0
            || accepting_bools.len() != num_states
            || transitions.len() != num_states.saturating_mul(256)
        {
            return Err(SchemaError::InvalidSchema(
                "corrupted DFA dimensions".to_string(),
            ));
        }
        let limit = num_states as u32;
        for &t in &transitions {
            if t != DEAD_STATE && t >= limit {
                return Err(SchemaError::InvalidSchema(
                    "corrupted DFA transition target out of bounds".to_string(),
                ));
            }
        }
        Ok(build_flat_dfa(num_states, &transitions, accepting_bools))
    }

    /// Serializes this DFA to a compact binary byte vector (`SMDF0001`).
    pub fn to_bytes(&self) -> Vec<u8> {
        let n = self.num_states as usize;
        let acc_bytes = n.div_ceil(8);
        let mut out = Vec::with_capacity(8 + 4 + acc_bytes + self.transitions.len() * 4);
        out.extend_from_slice(b"SMDF0001");
        out.extend_from_slice(&self.num_states.to_le_bytes());

        let mut acc_packed = vec![0u8; acc_bytes];
        for s in 0..n {
            if self.is_accepting(s as u32) {
                acc_packed[s >> 3] |= 1u8 << (s & 7);
            }
        }
        out.extend_from_slice(&acc_packed);

        for &t in &self.transitions {
            out.extend_from_slice(&t.to_le_bytes());
        }
        out
    }

    /// Deserializes a DFA previously written with [`Dfa::to_bytes`].
    pub fn from_bytes(data: &[u8]) -> Result<Self, SchemaError> {
        if data.len() < 12 || &data[0..8] != b"SMDF0001" {
            return Err(SchemaError::InvalidSchema(
                "invalid serialized DFA header".to_string(),
            ));
        }
        let num_states = u32::from_le_bytes(data[8..12].try_into().unwrap()) as usize;
        if num_states == 0 {
            return Err(SchemaError::InvalidSchema(
                "serialized DFA has zero states".to_string(),
            ));
        }
        let acc_bytes = num_states.div_ceil(8);
        let trans_len = num_states
            .checked_mul(256)
            .ok_or_else(|| SchemaError::InvalidSchema("serialized DFA size overflow".into()))?;
        let trans_bytes = trans_len
            .checked_mul(4)
            .ok_or_else(|| SchemaError::InvalidSchema("serialized DFA size overflow".into()))?;
        let expected_len = 12usize
            .checked_add(acc_bytes)
            .and_then(|v| v.checked_add(trans_bytes))
            .ok_or_else(|| SchemaError::InvalidSchema("serialized DFA size overflow".into()))?;
        if data.len() != expected_len {
            return Err(SchemaError::InvalidSchema(format!(
                "corrupted serialized DFA length: got {}, expected {expected_len}",
                data.len()
            )));
        }

        let acc_slice = &data[12..12 + acc_bytes];
        let mut accepting_bools = vec![false; num_states];
        for (s, slot) in accepting_bools.iter_mut().enumerate() {
            *slot = (acc_slice[s >> 3] & (1u8 << (s & 7))) != 0;
        }

        let trans_slice = &data[12 + acc_bytes..];
        let mut transitions = Vec::with_capacity(trans_len);
        for &chunk in trans_slice.as_chunks::<4>().0 {
            transitions.push(u32::from_le_bytes(chunk));
        }

        Self::from_raw_parts(num_states, transitions, &accepting_bools)
    }
}

/// Determinises `nfa`, prunes unreachable & dead states, and minimises via Hopcroft's algorithm.
pub(crate) fn compile_nfa_to_dfa(nfa: &Nfa, options: &CompileOptions) -> Result<Dfa, SchemaError> {
    try_compile_nfa_to_dfa(nfa, options)?.ok_or_else(|| {
        SchemaError::Unsatisfiable("compiled automaton has no accepting paths".to_string())
    })
}

/// Determinises `nfa` and returns `Ok(None)` when the automaton accepts no strings.
pub(crate) fn try_compile_nfa_to_dfa(
    nfa: &Nfa,
    options: &CompileOptions,
) -> Result<Option<Dfa>, SchemaError> {
    let raw = subset_construct(nfa, options.max_dfa_states)?;
    Ok(try_prune_dead_states(raw).map(hopcroft_minimise))
}

struct RawDfa {
    num_states: usize,
    transitions: Vec<u32>,
    accepting: Vec<bool>,
}

/// Precomputes epsilon-closures for every NFA state, retaining only "significant"
/// NFA states (states with outgoing byte transitions or `nfa.accept`).
fn precompute_epsilon_closures(nfa: &Nfa) -> Vec<Vec<u32>> {
    let n = nfa.states.len();
    let is_significant: Vec<bool> = (0..n)
        .map(|i| i as u32 == nfa.accept || !nfa.states[i].transitions.is_empty())
        .collect();

    let mut visited = vec![0u32; n];
    let mut epoch = 0u32;
    let mut stack = Vec::with_capacity(64);
    let mut closures = Vec::with_capacity(n);

    for start in 0..n {
        epoch += 1;
        stack.clear();
        stack.push(start as u32);
        visited[start] = epoch;

        let mut sig = Vec::new();
        while let Some(s) = stack.pop() {
            if is_significant[s as usize] {
                sig.push(s);
            }
            for &e in &nfa.states[s as usize].epsilons {
                if visited[e as usize] != epoch {
                    visited[e as usize] = epoch;
                    stack.push(e);
                }
            }
        }
        sig.sort_unstable();
        closures.push(sig);
    }
    closures
}

fn subset_construct(nfa: &Nfa, max_states: usize) -> Result<RawDfa, SchemaError> {
    let closures = precompute_epsilon_closures(nfa);
    let n = nfa.states.len();

    let mut state_map: FxHashMap<Vec<u32>, u32> = FxHashMap::default();
    let mut queue: VecDeque<Vec<u32>> = VecDeque::new();
    let mut transitions: Vec<u32> = Vec::new();
    let mut accepting: Vec<bool> = Vec::new();

    let start_set = closures[nfa.start as usize].clone();
    state_map.insert(start_set.clone(), 0);
    accepting.push(start_set.binary_search(&nfa.accept).is_ok());
    transitions.resize(256, DEAD_STATE);
    queue.push_back(start_set);

    // Reusable scratch buffers for epsilon union (epoch-stamped, zero per-step allocs).
    let mut mark = vec![0u32; n];
    let mut epoch = 0u32;
    let mut outgoing_sets: Vec<ByteSet> = Vec::new();
    let mut merged = Vec::new();

    while let Some(cur_set) = queue.pop_front() {
        let cur_id = state_map[&cur_set] as usize;
        outgoing_sets.clear();
        for &s in &cur_set {
            for &(bs, _) in &nfa.states[s as usize].transitions {
                outgoing_sets.push(bs);
            }
        }
        if outgoing_sets.is_empty() {
            continue;
        }

        let minterms = compute_minterms(&outgoing_sets);
        for m in minterms {
            let rep = match m.first_byte() {
                Some(b) => b,
                None => continue,
            };

            epoch += 1;
            merged.clear();
            for &s in &cur_set {
                for &(bs, dest) in &nfa.states[s as usize].transitions {
                    if bs.contains(rep) {
                        for &c in &closures[dest as usize] {
                            if mark[c as usize] != epoch {
                                mark[c as usize] = epoch;
                                merged.push(c);
                            }
                        }
                    }
                }
            }
            if merged.is_empty() {
                continue;
            }
            merged.sort_unstable();

            let next_id = if let Some(&id) = state_map.get(&merged) {
                id
            } else {
                let id = accepting.len();
                if id >= max_states {
                    return Err(SchemaError::StateBudgetExceeded { limit: max_states });
                }
                let next_key = merged.clone();
                state_map.insert(next_key, id as u32);
                accepting.push(merged.binary_search(&nfa.accept).is_ok());
                transitions.resize((id + 1) * 256, DEAD_STATE);
                queue.push_back(merged.clone());
                id as u32
            };

            let row_base = cur_id * 256;
            for b in m.iter() {
                transitions[row_base + (b as usize)] = next_id;
            }
        }
    }

    Ok(RawDfa {
        num_states: accepting.len(),
        transitions,
        accepting,
    })
}

/// Removes states that cannot reach any accepting state (non-co-reachable states).
fn try_prune_dead_states(raw: RawDfa) -> Option<RawDfa> {
    let n = raw.num_states;
    let mut rev: Vec<Vec<u32>> = vec![Vec::new(); n];
    for s in 0..n {
        let base = s * 256;
        for b in 0..256 {
            let t = raw.transitions[base + b];
            if t != DEAD_STATE {
                rev[t as usize].push(s as u32);
            }
        }
    }
    for preds in &mut rev {
        preds.sort_unstable();
        preds.dedup();
    }

    let mut co_reachable = vec![false; n];
    let mut queue = VecDeque::new();
    for (s, &acc) in raw.accepting.iter().enumerate() {
        if acc {
            co_reachable[s] = true;
            queue.push_back(s as u32);
        }
    }
    while let Some(t) = queue.pop_front() {
        for &p in &rev[t as usize] {
            if !co_reachable[p as usize] {
                co_reachable[p as usize] = true;
                queue.push_back(p);
            }
        }
    }

    if !co_reachable[0] {
        return None;
    }

    let mut remap = vec![DEAD_STATE; n];
    let mut live_count = 0usize;
    for (s, &alive) in co_reachable.iter().enumerate() {
        if alive {
            remap[s] = live_count as u32;
            live_count += 1;
        }
    }

    let mut new_trans = vec![DEAD_STATE; live_count * 256];
    let mut new_acc = vec![false; live_count];
    for s in 0..n {
        let new_s = remap[s];
        if new_s == DEAD_STATE {
            continue;
        }
        new_acc[new_s as usize] = raw.accepting[s];
        let old_base = s * 256;
        let new_base = (new_s as usize) * 256;
        for b in 0..256 {
            let old_t = raw.transitions[old_base + b];
            if old_t != DEAD_STATE {
                new_trans[new_base + b] = remap[old_t as usize];
            }
        }
    }

    Some(RawDfa {
        num_states: live_count,
        transitions: new_trans,
        accepting: new_acc,
    })
}

/// Computes global byte equivalence classes across all states in `raw`.
/// Returns `(byte_to_class, class_representatives)`.
fn compute_byte_classes(raw: &RawDfa) -> ([u8; 256], Vec<u8>) {
    let n = raw.num_states;
    let mut col_hashes: [(u64, u8); 256] = [(0, 0); 256];
    for (b, slot) in col_hashes.iter_mut().enumerate() {
        let mut h = FxHasher::default();
        for s in 0..n {
            raw.transitions[s * 256 + b].hash(&mut h);
        }
        *slot = (h.finish(), b as u8);
    }
    col_hashes.sort_unstable();

    let mut byte_to_class = [0u8; 256];
    let mut reps: Vec<u8> = Vec::new();
    let mut i = 0;
    while i < 256 {
        let h = col_hashes[i].0;
        let mut j = i + 1;
        while j < 256 && col_hashes[j].0 == h {
            j += 1;
        }
        // Within the same hash bucket, check exact column equality to prevent hash collisions.
        let mut bucket_reps: Vec<(u8, u8)> = Vec::new(); // (rep_byte, class_id)
        for &(_, b) in &col_hashes[i..j] {
            let found = bucket_reps.iter().find(|&&(rep, _)| {
                (0..n).all(|s| {
                    raw.transitions[s * 256 + (rep as usize)]
                        == raw.transitions[s * 256 + (b as usize)]
                })
            });
            if let Some(&(_, cls)) = found {
                byte_to_class[b as usize] = cls;
            } else {
                let cls = reps.len() as u8;
                reps.push(b);
                bucket_reps.push((b, cls));
                byte_to_class[b as usize] = cls;
            }
        }
        i = j;
    }

    (byte_to_class, reps)
}

/// Minimises `raw` (whose states are all reachable and co-reachable) using Hopcroft's algorithm.
fn hopcroft_minimise(raw: RawDfa) -> Dfa {
    let m = raw.num_states;
    if m == 1 {
        return build_flat_dfa(1, &raw.transitions, &raw.accepting);
    }

    let (_byte_to_class, class_reps) = compute_byte_classes(&raw);
    let num_classes = class_reps.len();

    // Virtual sink state `SINK = m` represents `DEAD_STATE`.
    let sink = m as u32;
    let total_states = m + 1;

    // Build inverse transition table: `inv[target * num_classes + c] -> Vec<source>`.
    let mut inv: Vec<Vec<u32>> = vec![Vec::new(); total_states * num_classes];
    for s in 0..m {
        let base = s * 256;
        for (c, &rep) in class_reps.iter().enumerate() {
            let t = raw.transitions[base + (rep as usize)];
            let target = if t == DEAD_STATE { sink } else { t };
            inv[(target as usize) * num_classes + c].push(s as u32);
        }
    }
    for c in 0..num_classes {
        inv[(sink as usize) * num_classes + c].push(sink);
    }

    // Initial partition: Accepting, NonAccepting (if non-empty), and Sink `{SINK}`.
    let mut blocks: Vec<Vec<u32>> = Vec::with_capacity(m.min(64) + 3);
    let mut acc_block = Vec::new();
    let mut non_acc_block = Vec::new();
    for (s, &is_acc) in raw.accepting.iter().enumerate() {
        if is_acc {
            acc_block.push(s as u32);
        } else {
            non_acc_block.push(s as u32);
        }
    }
    blocks.push(acc_block);
    if !non_acc_block.is_empty() {
        blocks.push(non_acc_block);
    }
    blocks.push(vec![sink]);

    let mut block_of = vec![0usize; total_states];
    for (b_id, blk) in blocks.iter().enumerate() {
        for &s in blk {
            block_of[s as usize] = b_id;
        }
    }

    // Put all initial blocks except the largest into the worklist.
    let largest_id = blocks
        .iter()
        .enumerate()
        .max_by_key(|(_, b)| b.len())
        .map(|(i, _)| i)
        .unwrap_or(0);
    let mut in_worklist = vec![false; blocks.len()];
    let mut worklist = Vec::new();
    for (b_id, slot) in in_worklist.iter_mut().enumerate() {
        if b_id != largest_id {
            *slot = true;
            worklist.push(b_id);
        }
    }

    // Scratch buffers reused across all splits.
    let mut pred_mark = vec![0u32; total_states];
    let mut pred_epoch = 0u32;
    let mut preds_in_x: Vec<u32> = Vec::new();
    let mut block_in_x: Vec<Vec<u32>> = vec![Vec::new(); total_states];
    let mut touched_blocks: Vec<usize> = Vec::new();
    let mut splitter_snapshot: Vec<u32> = Vec::new();

    while let Some(splitter_id) = worklist.pop() {
        in_worklist[splitter_id] = false;
        splitter_snapshot.clear();
        splitter_snapshot.extend_from_slice(&blocks[splitter_id]);

        for c in 0..num_classes {
            pred_epoch += 1;
            preds_in_x.clear();
            for &t in &splitter_snapshot {
                for &u in &inv[(t as usize) * num_classes + c] {
                    if pred_mark[u as usize] != pred_epoch {
                        pred_mark[u as usize] = pred_epoch;
                        preds_in_x.push(u);
                    }
                }
            }
            if preds_in_x.is_empty() {
                continue;
            }

            touched_blocks.clear();
            for &u in &preds_in_x {
                let b = block_of[u as usize];
                if block_in_x[b].is_empty() {
                    touched_blocks.push(b);
                }
                block_in_x[b].push(u);
            }

            for &b in &touched_blocks {
                let split_len = block_in_x[b].len();
                let full_len = blocks[b].len();
                if split_len < full_len {
                    // Split `blocks[b]` into `in_x` and `not_in_x`.
                    let in_x = std::mem::take(&mut block_in_x[b]);
                    let mut not_in_x = Vec::with_capacity(full_len - split_len);
                    for &s in &blocks[b] {
                        if pred_mark[s as usize] != pred_epoch {
                            not_in_x.push(s);
                        }
                    }

                    // Keep the larger half in `blocks[b]`, move the smaller half to `new_b`.
                    let (keep, move_out) = if not_in_x.len() >= in_x.len() {
                        (not_in_x, in_x)
                    } else {
                        (in_x, not_in_x)
                    };
                    blocks[b] = keep;

                    let new_b = blocks.len();
                    for &s in &move_out {
                        block_of[s as usize] = new_b;
                    }
                    blocks.push(move_out);
                    in_worklist.push(true);
                    worklist.push(new_b);
                    // Note: if `b` was already in worklist, both halves must be in worklist;
                    // if `b` was not in worklist, pushing the smaller half `new_b` suffices!
                } else {
                    block_in_x[b].clear();
                }
            }
        }
    }

    // Assign final state IDs `0..K`, mapping `block_of[0]` -> `0` and `sink` -> `DEAD_STATE`.
    let sink_block = block_of[sink as usize];
    let start_block = block_of[0];
    let mut block_to_state = vec![DEAD_STATE; blocks.len()];
    block_to_state[start_block] = 0;
    let mut next_state = 1u32;
    for (b_id, slot) in block_to_state.iter_mut().enumerate() {
        if b_id != sink_block && b_id != start_block {
            *slot = next_state;
            next_state += 1;
        }
    }

    let k = next_state as usize;
    let mut final_trans = vec![DEAD_STATE; k * 256];
    let mut final_acc = vec![false; k];

    for (b_id, blk) in blocks.iter().enumerate() {
        let st_id = block_to_state[b_id];
        if st_id == DEAD_STATE {
            continue;
        }
        let rep_old = blk[0] as usize;
        final_acc[st_id as usize] = raw.accepting[rep_old];
        let old_base = rep_old * 256;
        let new_base = (st_id as usize) * 256;
        for b in 0..256 {
            let old_t = raw.transitions[old_base + b];
            if old_t != DEAD_STATE {
                final_trans[new_base + b] = block_to_state[block_of[old_t as usize]];
            }
        }
    }

    build_flat_dfa(k, &final_trans, &final_acc)
}

fn build_flat_dfa(num_states: usize, transitions: &[u32], accepting_bools: &[bool]) -> Dfa {
    let words = num_states.div_ceil(64);
    let mut accepting = vec![0u64; words];
    let mut valid_bytes = vec![0u64; num_states * 4];
    let mut self_loop_summary = vec![0u64; num_states];

    let mut used_buckets = 0u64;
    for &b_id in &BYTE_TO_SUMMARY_BUCKET {
        used_buckets |= 1u64 << b_id;
    }

    for s in 0..num_states {
        if accepting_bools[s] {
            accepting[s >> 6] |= 1u64 << (s & 63);
        }
        let row_base = s * 256;
        let vb_base = s * 4;
        let mut non_loop_buckets = !used_buckets;
        for b in 0..256 {
            let next = transitions[row_base + b];
            if next != DEAD_STATE {
                valid_bytes[vb_base + (b >> 6)] |= 1u64 << (b & 63);
            }
            if next != s as u32 {
                non_loop_buckets |= 1u64 << BYTE_TO_SUMMARY_BUCKET[b];
            }
        }
        self_loop_summary[s] = !non_loop_buckets;
    }

    Dfa {
        num_states: num_states as u32,
        start_state: 0,
        transitions: transitions.to_vec(),
        accepting,
        valid_bytes,
        self_loop_summary,
    }
}
