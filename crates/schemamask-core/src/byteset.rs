//! Compact 256-bit set representing a subset of byte values `0..=255`.

/// A packed 256-bit set over `u8` values.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ByteSet {
    words: [u64; 4],
}

impl ByteSet {
    /// Empty byte set.
    pub const EMPTY: Self = Self { words: [0; 4] };

    /// Full byte set (`0..=255`).
    pub const ALL: Self = Self {
        words: [u64::MAX; 4],
    };

    /// Creates a singleton byte set containing only `b`.
    #[inline]
    pub const fn singleton(b: u8) -> Self {
        let mut words = [0u64; 4];
        words[(b >> 6) as usize] = 1u64 << (b & 63);
        Self { words }
    }

    /// Creates a byte set containing the inclusive range `start..=end`.
    pub fn range(start: u8, end: u8) -> Self {
        let mut set = Self::EMPTY;
        if start <= end {
            for b in start..=end {
                set.insert(b);
            }
        }
        set
    }

    /// Creates a byte set from a slice of bytes.
    pub fn from_bytes(bytes: &[u8]) -> Self {
        let mut set = Self::EMPTY;
        for &b in bytes {
            set.insert(b);
        }
        set
    }

    /// Inserts byte `b`.
    #[inline]
    pub fn insert(&mut self, b: u8) {
        self.words[(b >> 6) as usize] |= 1u64 << (b & 63);
    }

    /// Removes byte `b`.
    #[inline]
    pub fn remove(&mut self, b: u8) {
        self.words[(b >> 6) as usize] &= !(1u64 << (b & 63));
    }

    /// Returns `true` if `b` is in the set.
    #[inline]
    pub const fn contains(&self, b: u8) -> bool {
        (self.words[(b >> 6) as usize] & (1u64 << (b & 63))) != 0
    }

    /// Returns `true` if the set is empty.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.words[0] == 0 && self.words[1] == 0 && self.words[2] == 0 && self.words[3] == 0
    }

    /// Bitwise union (`self | other`).
    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self {
            words: [
                self.words[0] | other.words[0],
                self.words[1] | other.words[1],
                self.words[2] | other.words[2],
                self.words[3] | other.words[3],
            ],
        }
    }

    /// Bitwise intersection (`self & other`).
    #[inline]
    pub const fn intersect(self, other: Self) -> Self {
        Self {
            words: [
                self.words[0] & other.words[0],
                self.words[1] & other.words[1],
                self.words[2] & other.words[2],
                self.words[3] & other.words[3],
            ],
        }
    }

    /// Bitwise complement (`!self`).
    #[inline]
    pub const fn complement(self) -> Self {
        Self {
            words: [
                !self.words[0],
                !self.words[1],
                !self.words[2],
                !self.words[3],
            ],
        }
    }

    /// Returns the raw `[u64; 4]` backing words.
    #[inline]
    pub const fn words(&self) -> &[u64; 4] {
        &self.words
    }

    /// Returns the lowest byte in the set, if non-empty.
    #[inline]
    pub fn first_byte(&self) -> Option<u8> {
        for (idx, &w) in self.words.iter().enumerate() {
            if w != 0 {
                let bit = w.trailing_zeros() as u8;
                return Some((idx as u8) * 64 + bit);
            }
        }
        None
    }

    /// Iterates over all bytes in ascending order.
    pub fn iter(&self) -> ByteSetIter {
        ByteSetIter {
            words: self.words,
            word_idx: 0,
        }
    }
}

/// Iterator over bytes in a `ByteSet`.
pub struct ByteSetIter {
    words: [u64; 4],
    word_idx: usize,
}

impl Iterator for ByteSetIter {
    type Item = u8;

    #[inline]
    fn next(&mut self) -> Option<u8> {
        while self.word_idx < 4 {
            let w = self.words[self.word_idx];
            if w != 0 {
                let tz = w.trailing_zeros() as u8;
                self.words[self.word_idx] &= w - 1;
                return Some((self.word_idx as u8) * 64 + tz);
            }
            self.word_idx += 1;
        }
        None
    }
}

/// Computes disjoint byte-equivalence classes (minterms) induced by `sets`.
///
/// Each returned `ByteSet` is non-empty, pairwise disjoint, and every byte in
/// `0..=255` that belongs to at least one input set belongs to exactly one
/// returned minterm.
pub fn compute_minterms(sets: &[ByteSet]) -> Vec<ByteSet> {
    let mut active_union = ByteSet::EMPTY;
    for &s in sets {
        active_union = active_union.union(s);
    }
    if active_union.is_empty() {
        return Vec::new();
    }

    let mut classes = vec![active_union];
    for &s in sets {
        if s.is_empty() {
            continue;
        }
        let mut next = Vec::with_capacity(classes.len() * 2);
        for c in classes {
            let inside = c.intersect(s);
            let outside = c.intersect(s.complement());
            if !inside.is_empty() {
                next.push(inside);
            }
            if !outside.is_empty() {
                next.push(outside);
            }
        }
        classes = next;
    }
    classes
}

/// Maps each byte `0..=255` to a 64-bit summary bucket `0..64` for O(1) trie-subtree
/// self-loop pruning. Separates control chars, space, quotes, backslashes, structural
/// punctuation, digits, letters, and high UTF-8 bytes so common ASCII subtrees skip DFS.
pub const BYTE_TO_SUMMARY_BUCKET: [u8; 256] = {
    let mut table = [0u8; 256];
    let mut b = 0usize;
    while b < 256 {
        let bucket = match b as u8 {
            0x00..=0x08 | 0x0B | 0x0C | 0x0E..=0x1F => 0,
            b'\t' => 1,
            b'\n' => 2,
            b'\r' => 3,
            b' ' => 4,
            b'"' => 5,
            b'\\' => 6,
            b'/' => 7,
            b',' => 8,
            b':' => 9,
            b'{' => 10,
            b'}' => 11,
            b'[' => 12,
            b']' => 13,
            b'-' => 14,
            b'+' => 15,
            b'.' => 16,
            b'0' => 17,
            b'1'..=b'9' => 18,
            b'e' | b'E' => 19,
            b'a'..=b'd' | b'f'..=b'z' => 20 + ((b as u8 - b'a') % 16),
            b'A'..=b'D' | b'F'..=b'Z' => 36 + ((b as u8 - b'A') % 16),
            0x7F => 52,
            0x80..=0xBF => 53,
            0xC0..=0xDF => 54,
            0xE0..=0xEF => 55,
            0xF0..=0xFF => 56,
            _ => 57 + ((b as u8) % 7), // remaining printable ASCII symbols
        };
        table[b] = bucket;
        b += 1;
    }
    table
};
