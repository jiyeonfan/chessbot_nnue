//! Transposition table with cache-friendly 16-byte entries.

pub const BOUND_NONE: u8 = 0;
pub const BOUND_EXACT: u8 = 1;
pub const BOUND_LOWER: u8 = 2;
pub const BOUND_UPPER: u8 = 3;

pub const MATE_SCORE: i32 = 30_000;
pub const MATE_THRESHOLD: i32 = MATE_SCORE - 1_000;

#[repr(C, align(16))]
#[derive(Clone, Copy, Default)]
pub struct TTEntry {
    pub key: u64,
    pub mv: u16,
    pub score: i16,
    pub depth: i8,
    pub bound: u8,
    pub generation: u8,
    pub _pad: u8,
}

const _: () = assert!(std::mem::size_of::<TTEntry>() == 16);

#[derive(Clone, Copy, Debug)]
pub struct TTProbe {
    pub mv: u16,
    pub score: i32,
    pub depth: i32,
    pub bound: u8,
}

pub struct TranspositionTable {
    entries: Vec<TTEntry>,
    /// Index of the first usable entry in `entries`. On Linux, large tables are
    /// shifted so the used slice starts on a 2 MiB boundary and backed by
    /// transparent huge pages.
    start: usize,
    mask: usize,
    generation: u8,
}

const HUGE_PAGE_SIZE: usize = 2 << 20;
const MADV_HUGEPAGE: i32 = 14;

impl TranspositionTable {
    /// Allocates a table of roughly `mb` MiB (largest power-of-two entry
    /// count that fits). Minimum 1 MiB.
    pub fn new(mb: usize) -> Self {
        let max_entries = (mb.max(1).saturating_mul(1024 * 1024)) / std::mem::size_of::<TTEntry>();
        let mut count = 1usize;
        while count.saturating_mul(2) <= max_entries {
            count *= 2;
        }
        let bytes = count * std::mem::size_of::<TTEntry>();

        // On Linux, align the table to a 2 MiB boundary and ask the kernel for
        // transparent huge pages before faulting the memory in. This shrinks
        // the TLB footprint of a 16 MiB table from 4096 to 8 pages.
        let extra = if cfg!(target_os = "linux") && bytes >= HUGE_PAGE_SIZE {
            HUGE_PAGE_SIZE / std::mem::size_of::<TTEntry>()
        } else {
            0
        };
        let total = count + extra;
        let mut entries = Vec::with_capacity(total);
        let mut start = 0usize;
        if extra > 0 {
            let base = entries.as_ptr() as usize;
            let aligned = (base + HUGE_PAGE_SIZE - 1) & !(HUGE_PAGE_SIZE - 1);
            start = (aligned - base) / std::mem::size_of::<TTEntry>();
            #[cfg(target_os = "linux")]
            unsafe {
                extern "C" {
                    fn madvise(addr: *mut std::ffi::c_void, len: usize, advice: i32) -> i32;
                }
                let _ = madvise(aligned as *mut std::ffi::c_void, bytes, MADV_HUGEPAGE);
            }
        }
        entries.resize(total, TTEntry::default());
        Self { entries, start, mask: count - 1, generation: 0 }
    }

    #[inline(always)]
    fn slice(&self) -> &[TTEntry] {
        let count = self.mask + 1;
        &self.entries[self.start..self.start + count]
    }

    /// Entry count, useful for logging/tests.
    pub fn len(&self) -> usize {
        self.mask + 1
    }

    pub fn is_empty(&self) -> bool {
        false
    }

    pub fn hashfull(&self) -> usize {
        // Sample the first 1000 entries for UCI's "hashfull" reporting.
        let entries = self.slice();
        let sample = entries.len().min(1000);
        let used = entries[..sample]
            .iter()
            .filter(|e| e.bound != BOUND_NONE && e.generation == self.generation)
            .count();
        used * 1000 / sample.max(1)
    }

    pub fn clear(&mut self) {
        let count = self.mask + 1;
        for e in &mut self.entries[self.start..self.start + count] {
            *e = TTEntry::default();
        }
        self.generation = 0;
    }

    pub fn new_search(&mut self) {
        self.generation = self.generation.wrapping_add(1);
        if self.generation == 0 {
            self.generation = 1;
        }
    }

    #[inline]
    fn index(&self, key: u64) -> usize {
        (key as usize) & self.mask
    }

    /// Warms the cache line for the entry that `probe(key, ..)` will read.
    /// Issued after a move is made so the memory latency overlaps the rest of
    /// the move setup instead of stalling at the child node's probe.
    #[inline(always)]
    pub fn prefetch(&self, key: u64) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
            // Must match the indexing used by `probe`, including the huge-page
            // alignment offset.
            let ptr =
                self.entries.as_ptr().add(self.start + self.index(key)) as *const i8;
            _mm_prefetch(ptr, _MM_HINT_T0);
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = self.index(key);
        }
    }

    #[inline(always)]
    pub fn probe(&self, key: u64, ply: usize) -> Option<TTProbe> {
        let e = self.entries[self.start + self.index(key)];
        if e.key != key || e.bound == BOUND_NONE {
            return None;
        }
        Some(TTProbe {
            mv: e.mv,
            score: score_from_tt(i32::from(e.score), ply),
            depth: i32::from(e.depth),
            bound: e.bound,
        })
    }

    #[inline(always)]
    pub fn store(&mut self, key: u64, mv: u16, score: i32, depth: i32, bound: u8, ply: usize) {
        let idx = self.start + self.index(key);
        let old = self.entries[idx];
        let replace = old.key == key
            || old.bound == BOUND_NONE
            || old.generation != self.generation
            || depth + 2 >= i32::from(old.depth);
        if replace {
            self.entries[idx] = TTEntry {
                key,
                mv,
                score: score_to_tt(score, ply).clamp(i16::MIN as i32, i16::MAX as i32) as i16,
                depth: depth.clamp(-128, 127) as i8,
                bound,
                generation: self.generation,
                _pad: 0,
            };
        }
    }
}

#[inline]
fn score_to_tt(score: i32, ply: usize) -> i32 {
    if score > MATE_THRESHOLD {
        score + ply as i32
    } else if score < -MATE_THRESHOLD {
        score - ply as i32
    } else {
        score
    }
}

#[inline]
fn score_from_tt(score: i32, ply: usize) -> i32 {
    if score > MATE_THRESHOLD {
        score - ply as i32
    } else if score < -MATE_THRESHOLD {
        score + ply as i32
    } else {
        score
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_and_mate_adjustment() {
        let mut tt = TranspositionTable::new(1);
        assert!(tt.len().is_power_of_two());
        tt.new_search();
        let key = 0x1234_5678_9abc_def0;
        tt.store(key, 42, 123, 5, BOUND_EXACT, 2);
        let p = tt.probe(key, 2).unwrap();
        assert_eq!(p.mv, 42);
        assert_eq!(p.score, 123);
        assert_eq!(p.depth, 5);
        assert_eq!(p.bound, BOUND_EXACT);

        let mate = MATE_SCORE - 7;
        tt.store(key, 1, mate, 3, BOUND_EXACT, 4);
        assert_eq!(tt.probe(key, 4).unwrap().score, mate);
        // Probing from a shallower ply shifts the mate distance accordingly.
        assert_eq!(tt.probe(key, 2).unwrap().score, mate + 2);
        assert_ne!(tt.probe(key ^ 1, 0).map(|p| p.score), Some(mate));
    }
}
