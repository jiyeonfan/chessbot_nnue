//! Learned move-ordering policy: a small linear model over move features,
//! trained offline from self-play best moves (`policy_trainer`) and used by
//! the search to order quiet moves.
//!
//! Feature blocks (i16 quantised logits, 29,440 weights total):
//!   piece_type * 4096 + from * 64 + to   (24,576)
//!   from * 64 + to                       (4,096)
//!   piece_type * 64 + to                 (384)
//!   piece_type * 64 + from               (384)
//!
//! File format: `CBOTPOL1` magic, u32 LE feature count, then i16 LE weights.

use std::sync::Arc;

use cozy_chess::{Piece, Square};

pub const MAGIC: &[u8; 8] = b"CBOTPOL1";
/// Number of policy weights.
pub const FEATURES: usize = 6 * 4096 + 4096 + 6 * 64 + 6 * 64;
/// Exact file size in bytes.
pub const FILE_LEN: usize = 8 + 4 + FEATURES * 2;
/// Maximum absolute policy bonus added to a quiet move's ordering score.
pub const MAX_BONUS: i32 = 50_000;

pub struct Policy {
    weights: Vec<i16>,
}

impl std::fmt::Debug for Policy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Policy").field("features", &self.weights.len()).finish()
    }
}

impl Policy {
    pub fn load(path: &str) -> Result<Arc<Self>, String> {
        let bytes = std::fs::read(path)
            .map_err(|e| format!("failed to read PolicyFile '{path}': {e}"))?;
        Self::from_bytes(&bytes).map(Arc::new)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() != FILE_LEN {
            return Err(format!(
                "PolicyFile size {} does not match expected {FILE_LEN}",
                bytes.len()
            ));
        }
        if &bytes[..8] != MAGIC {
            return Err("PolicyFile has bad magic".to_string());
        }
        let count = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        if count != FEATURES {
            return Err(format!("PolicyFile feature count {count} != {FEATURES}"));
        }
        let mut weights = Vec::with_capacity(FEATURES);
        for i in 0..FEATURES {
            let off = 12 + i * 2;
            weights.push(i16::from_le_bytes([bytes[off], bytes[off + 1]]));
        }
        Ok(Self { weights })
    }

    /// Policy ordering bonus for `piece` moving `from -> to`.
    #[inline(always)]
    pub fn score(&self, piece: Piece, from: Square, to: Square) -> i32 {
        let pt = piece as usize;
        let f = from as usize;
        let t = to as usize;
        let w = &self.weights;
        let a = pt * 4096 + f * 64 + t;
        let b = 6 * 4096 + f * 64 + t;
        let c = 6 * 4096 + 4096 + pt * 64 + t;
        let d = 6 * 4096 + 4096 + 384 + pt * 64 + f;
        let s = i32::from(w[a]) + i32::from(w[b]) + i32::from(w[c]) + i32::from(w[d]);
        s.clamp(-MAX_BONUS, MAX_BONUS)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_and_score() {
        let mut bytes = Vec::with_capacity(FILE_LEN);
        bytes.extend_from_slice(MAGIC);
        bytes.extend_from_slice(&(FEATURES as u32).to_le_bytes());
        let mut w = vec![0i16; FEATURES];
        let pt = Piece::Knight as usize;
        let from = 1usize; // B1
        let to = 18usize; // C3
        w[pt * 4096 + from * 64 + to] = 100;
        w[6 * 4096 + from * 64 + to] = 20;
        w[6 * 4096 + 4096 + pt * 64 + to] = 30;
        w[6 * 4096 + 4096 + 384 + pt * 64 + from] = 40;
        for v in &w {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let p = Policy::from_bytes(&bytes).unwrap();
        let sq_from = Square::index(from);
        let sq_to = Square::index(to);
        assert_eq!(p.score(Piece::Knight, sq_from, sq_to), 190);
        assert_eq!(p.score(Piece::Pawn, sq_from, sq_to), 20);
        assert!(Policy::from_bytes(&bytes[..bytes.len() - 1]).is_err());
    }
}
