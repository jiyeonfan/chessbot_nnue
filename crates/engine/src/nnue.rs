//! Quantized `(768 -> 128) x 2 -> 1` dual-perspective SCReLU NNUE inference.
//!
//! Weight layout matches bullet's `SavedFormat` exactly:
//!   - `l0w`: column-major `768 x 128`, quantized with `QA = 255` (i16)
//!   - `l0b`: `128`, quantized with `QA = 255` (i16)
//!   - `l1w`: `256`, quantized with `QB = 64` (i16)
//!   - `l1b`: `1`, quantized with `QA * QB` (i16)
//!
//! Two output heads are supported:
//!   - plain (`NETWORK_SIZE` bytes): one output neuron shared by all positions;
//!   - output-bucketed (`NETWORK_SIZE_BUCKETED` bytes): 8 material-count output
//!     buckets (`MaterialCount::<8>` in bullet), with transposed `l1w` laid out
//!     as `[bucket][2 * HIDDEN_SIZE]` for contiguous inference.
//!
//! The structs are `#[repr(C)]` with 64-byte aligned accumulators so they can
//! be loaded directly from bullet's padded `quantised.bin`.

use std::alloc::{alloc, Layout};
use std::ptr;
use std::sync::Arc;

use cozy_chess::{Board, Color, Piece, Square};

use crate::threats;

pub const HIDDEN_SIZE: usize = 128;
/// Hidden width of the optional wider plain network.
pub const HIDDEN_SIZE_LARGE: usize = 256;
/// Hidden width of the optional 512-wide plain network.
pub const HIDDEN_SIZE_HUGE: usize = 512;
pub const SCALE: i32 = 400;
pub const QA: i16 = 255;
pub const QB: i16 = 64;
pub const INPUTS: usize = 768;
/// Number of output buckets used by the optional material-bucketed network.
pub const OUTPUT_BUCKETS: usize = 8;
/// Number of king buckets used by the optional input-bucketed network
/// (bullet's `ChessBucketsMirrored` with the 10-bucket layout below).
pub const INPUT_BUCKETS: usize = 10;
pub const INPUTS_BUCKETED: usize = INPUTS * INPUT_BUCKETS;

/// King-square bucket layout matching bullet's `ChessBucketsMirrored`: indexed
/// by `rank * 4 + mirrored_file`, where `mirrored_file` folds a..h onto d..a.
#[rustfmt::skip]
const BUCKET_LAYOUT: [usize; 32] = [
    0, 1, 2, 3,
    4, 4, 5, 5,
    6, 6, 6, 6,
    7, 7, 7, 7,
    8, 8, 8, 8,
    8, 8, 8, 8,
    9, 9, 9, 9,
    9, 9, 9, 9,
];
const MIRROR_FILE: [usize; 8] = [0, 1, 2, 3, 3, 2, 1, 0];

/// Column of the feature-weight matrix (`768` columns of `HIDDEN_SIZE` i16s).
#[derive(Clone, Copy)]
#[repr(C, align(64))]
pub struct Accumulator {
    pub vals: [i16; HIDDEN_SIZE],
}

impl Accumulator {
    #[inline(always)]
    pub fn new(net: &Network) -> Self {
        *net.feature_bias()
    }

    #[inline(always)]
    pub fn add_feature(&mut self, feature_idx: usize, net: &Network) {
        let w = &net.feature_weights()[feature_idx].vals;
        for (dst, src) in self.vals.iter_mut().zip(w.iter()) {
            *dst = dst.wrapping_add(*src);
        }
    }

    #[inline(always)]
    pub fn remove_feature(&mut self, feature_idx: usize, net: &Network) {
        let w = &net.feature_weights()[feature_idx].vals;
        for (dst, src) in self.vals.iter_mut().zip(w.iter()) {
            *dst = dst.wrapping_sub(*src);
        }
    }
}

impl Default for Accumulator {
    fn default() -> Self {
        Self { vals: [0; HIDDEN_SIZE] }
    }
}

/// 256-wide accumulator for the optional wider plain network.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
pub struct AccumulatorLarge {
    pub vals: [i16; HIDDEN_SIZE_LARGE],
}

impl AccumulatorLarge {
    #[inline(always)]
    pub fn add_row(&mut self, row: &[i16; HIDDEN_SIZE_LARGE]) {
        for (dst, src) in self.vals.iter_mut().zip(row.iter()) {
            *dst = dst.wrapping_add(*src);
        }
    }

    #[inline(always)]
    pub fn remove_row(&mut self, row: &[i16; HIDDEN_SIZE_LARGE]) {
        for (dst, src) in self.vals.iter_mut().zip(row.iter()) {
            *dst = dst.wrapping_sub(*src);
        }
    }
}

impl Default for AccumulatorLarge {
    fn default() -> Self {
        Self { vals: [0; HIDDEN_SIZE_LARGE] }
    }
}

/// 512-wide accumulator for the optional huge plain network.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
pub struct AccumulatorHuge {
    pub vals: [i16; HIDDEN_SIZE_HUGE],
}

impl AccumulatorHuge {
    #[inline(always)]
    pub fn add_row(&mut self, row: &[i16; HIDDEN_SIZE_HUGE]) {
        for (dst, src) in self.vals.iter_mut().zip(row.iter()) {
            *dst = dst.wrapping_add(*src);
        }
    }

    #[inline(always)]
    pub fn remove_row(&mut self, row: &[i16; HIDDEN_SIZE_HUGE]) {
        for (dst, src) in self.vals.iter_mut().zip(row.iter()) {
            *dst = dst.wrapping_sub(*src);
        }
    }
}

impl Default for AccumulatorHuge {
    fn default() -> Self {
        Self { vals: [0; HIDDEN_SIZE_HUGE] }
    }
}

/// Plain single-output network saved by bullet (`quantised.bin`).
#[repr(C, align(64))]
pub struct NetworkPlain {
    /// Column-major `HIDDEN_SIZE x 768`, quantized with QA.
    pub feature_weights: [Accumulator; INPUTS],
    /// Feature bias, quantized with QA.
    pub feature_bias: Accumulator,
    /// Output weights (own half then opponent half), quantized with QB.
    pub output_weights: [i16; 2 * HIDDEN_SIZE],
    /// Output bias, quantized with QA * QB.
    pub output_bias: i16,
}

/// Material-bucketed output network (`MaterialCount::<8>`), weights transposed
/// by bullet so each bucket's `2 * HIDDEN_SIZE` output weights are contiguous.
#[repr(C, align(64))]
pub struct NetworkBucketed {
    pub feature_weights: [Accumulator; INPUTS],
    pub feature_bias: Accumulator,
    /// `[bucket][2 * HIDDEN_SIZE]`, quantized with QB.
    pub output_weights: [i16; OUTPUT_BUCKETS * 2 * HIDDEN_SIZE],
    /// One bias per bucket, quantized with QA * QB.
    pub output_bias: [i16; OUTPUT_BUCKETS],
}

/// King-bucketed input + material-bucketed output network (bullet's
/// `ChessBucketsMirrored` 10-bucket inputs with the factorised `l0f` merged
/// into `l0w`, plus `MaterialCount::<8>` outputs).
#[repr(C, align(64))]
pub struct NetworkInputBucketed {
    pub feature_weights: [Accumulator; INPUTS_BUCKETED],
    pub feature_bias: Accumulator,
    pub output_weights: [i16; OUTPUT_BUCKETS * 2 * HIDDEN_SIZE],
    pub output_bias: [i16; OUTPUT_BUCKETS],
}

/// Wider plain network `(768 -> 256) x 2 -> 1`.
#[repr(C, align(64))]
pub struct NetworkPlainLarge {
    pub feature_weights: [AccumulatorLarge; INPUTS],
    pub feature_bias: AccumulatorLarge,
    pub output_weights: [i16; 2 * HIDDEN_SIZE_LARGE],
    pub output_bias: i16,
}

/// Threat-augmented plain network `((768 + 59808) -> 128) x 2 -> 1`.
#[repr(C, align(64))]
pub struct NetworkThreats {
    pub feature_weights: [Accumulator; threats::TOTAL_INPUTS],
    pub feature_bias: Accumulator,
    pub output_weights: [i16; 2 * HIDDEN_SIZE],
    pub output_bias: i16,
}

/// Threat-augmented 256-wide plain network `((768 + 59808) -> 256) x 2 -> 1`.
#[repr(C, align(64))]
pub struct NetworkThreatsLarge {
    pub feature_weights: [AccumulatorLarge; threats::TOTAL_INPUTS],
    pub feature_bias: AccumulatorLarge,
    pub output_weights: [i16; 2 * HIDDEN_SIZE_LARGE],
    pub output_bias: i16,
}

/// Compact-threat plain network `((768 + 3840) -> 128) x 2 -> 1`.
#[repr(C, align(64))]
pub struct NetworkCompactThreats {
    pub feature_weights: [Accumulator; threats::COMPACT_TOTAL_INPUTS],
    pub feature_bias: Accumulator,
    pub output_weights: [i16; 2 * HIDDEN_SIZE],
    pub output_bias: i16,
}

/// 512-wide plain network `(768 -> 512) x 2 -> 1`.
#[repr(C, align(64))]
pub struct NetworkPlainHuge {
    pub feature_weights: [AccumulatorHuge; INPUTS],
    pub feature_bias: AccumulatorHuge,
    pub output_weights: [i16; 2 * HIDDEN_SIZE_HUGE],
    pub output_bias: i16,
}

/// Loaded quantized network, auto-detected from file size.
pub enum Network {
    Plain(NetworkPlain),
    Bucketed(NetworkBucketed),
    /// Boxed because the 1.97 MB struct would otherwise blow small thread stacks.
    InputBucketed(Box<NetworkInputBucketed>),
    /// Boxed 256-wide plain network (~395 KB struct).
    PlainLarge(Box<NetworkPlainLarge>),
    /// Boxed 512-wide plain network (~790 KB struct).
    PlainHuge(Box<NetworkPlainHuge>),
    /// Boxed threat-augmented plain network (~15.5 MB struct).
    Threats(Box<NetworkThreats>),
    /// Boxed threat-augmented 256-wide plain network (~31 MB struct).
    ThreatsLarge(Box<NetworkThreatsLarge>),
    /// Boxed compact-threat plain network (~1.18 MB struct).
    CompactThreats(Box<NetworkCompactThreats>),
}

/// Exactly matches the size of bullet's 64-byte padded plain `quantised.bin`.
pub const NETWORK_SIZE: usize = std::mem::size_of::<NetworkPlain>();
/// Size of bullet's padded 8-output-bucket `quantised.bin`.
pub const NETWORK_SIZE_BUCKETED: usize = std::mem::size_of::<NetworkBucketed>();
/// Size of bullet's padded 10-input-bucket + 8-output-bucket `quantised.bin`.
pub const NETWORK_SIZE_INPUT_BUCKETED: usize = std::mem::size_of::<NetworkInputBucketed>();
/// Size of the padded 256-wide plain `quantised.bin`.
pub const NETWORK_SIZE_LARGE: usize = std::mem::size_of::<NetworkPlainLarge>();
/// Size of the padded 512-wide plain `quantised.bin`.
pub const NETWORK_SIZE_HUGE: usize = std::mem::size_of::<NetworkPlainHuge>();
/// Size of the padded 128-wide threat-augmented `quantised.bin`.
pub const NETWORK_SIZE_THREATS: usize = std::mem::size_of::<NetworkThreats>();
/// Size of the padded 256-wide threat-augmented `quantised.bin`.
pub const NETWORK_SIZE_THREATS_LARGE: usize = std::mem::size_of::<NetworkThreatsLarge>();
/// Size of the padded compact-threat `quantised.bin`.
pub const NETWORK_SIZE_COMPACT_THREATS: usize = std::mem::size_of::<NetworkCompactThreats>();

const _: () = assert!(NETWORK_SIZE == 197_440);
const _: () = assert!(NETWORK_SIZE_BUCKETED == 201_024);
const _: () = assert!(NETWORK_SIZE_INPUT_BUCKETED == 1_970_496);
const _: () = assert!(NETWORK_SIZE_LARGE == 394_816);
const _: () = assert!(NETWORK_SIZE_HUGE == 789_568);
const _: () = assert!(NETWORK_SIZE_THREATS == 15_508_288);
const _: () = assert!(NETWORK_SIZE_THREATS_LARGE == 31_016_512);
const _: () = assert!(NETWORK_SIZE_COMPACT_THREATS == 1_180_480);

fn load_struct<T>(bytes: &[u8], label: &str) -> Result<T, String> {
    let layout = Layout::new::<T>();
    let need = layout.size();
    if bytes.len() < need {
        return Err(format!(
            "{label} too small: got {} bytes, expected at least {need}",
            bytes.len()
        ));
    }
    // SAFETY: layout is non-zero sized; we check for null and fully
    // initialize the allocation via copy_nonoverlapping below.
    let raw = unsafe { alloc(layout) as *mut u8 };
    if raw.is_null() {
        return Err("failed to allocate network".to_string());
    }
    let value = unsafe {
        ptr::copy_nonoverlapping(bytes.as_ptr(), raw, need);
        let value = ptr::read(raw as *const T);
        std::alloc::dealloc(raw, layout);
        value
    };
    Ok(value)
}

/// Heap-allocates `T` and copies the quantized bytes into it, avoiding a
/// multi-megabyte by-value temporary on the stack.
fn load_struct_boxed<T>(bytes: &[u8], label: &str) -> Result<Box<T>, String> {
    let layout = Layout::new::<T>();
    let need = layout.size();
    if bytes.len() < need {
        return Err(format!(
            "{label} too small: got {} bytes, expected at least {need}",
            bytes.len()
        ));
    }
    // SAFETY: `layout` has non-zero size; we check for allocation failure and
    // copy `need` initialized bytes into the allocation before boxing it.
    unsafe {
        let raw = alloc(layout) as *mut T;
        if raw.is_null() {
            return Err("failed to allocate network".to_string());
        }
        ptr::copy_nonoverlapping(bytes.as_ptr(), raw as *mut u8, need);
        Ok(Box::from_raw(raw))
    }
}

impl Network {
    /// Loads a quantized network written by bullet (`quantised.bin`).
    pub fn from_file(path: &str) -> Result<Arc<Self>, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("failed to read EvalFile '{path}': {e}"))?;
        Self::from_bytes(&bytes).map(Arc::new)
    }

    /// Copies a quantized buffer into a 64-byte aligned network.
    /// The architecture is detected from the padded buffer size.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() >= NETWORK_SIZE_THREATS_LARGE {
            load_struct_boxed::<NetworkThreatsLarge>(bytes, "EvalFile (threats 256)")
                .map(Network::ThreatsLarge)
        } else if bytes.len() >= NETWORK_SIZE_THREATS {
            load_struct_boxed::<NetworkThreats>(bytes, "EvalFile (threats)")
                .map(Network::Threats)
        } else if bytes.len() >= NETWORK_SIZE_COMPACT_THREATS
            && bytes.len() < NETWORK_SIZE_INPUT_BUCKETED
        {
            load_struct_boxed::<NetworkCompactThreats>(bytes, "EvalFile (compact threats)")
                .map(Network::CompactThreats)
        } else if bytes.len() >= NETWORK_SIZE_HUGE && bytes.len() < NETWORK_SIZE_COMPACT_THREATS {
            load_struct_boxed::<NetworkPlainHuge>(bytes, "EvalFile (plain 512)")
                .map(Network::PlainHuge)
        } else if bytes.len() >= NETWORK_SIZE_LARGE && bytes.len() < NETWORK_SIZE_HUGE {
            load_struct_boxed::<NetworkPlainLarge>(bytes, "EvalFile (plain 256)")
                .map(Network::PlainLarge)
        } else if bytes.len() >= NETWORK_SIZE_INPUT_BUCKETED {
            load_struct_boxed::<NetworkInputBucketed>(bytes, "EvalFile (input-bucketed)")
                .map(Network::InputBucketed)
        } else if bytes.len() >= NETWORK_SIZE_BUCKETED {
            load_struct::<NetworkBucketed>(bytes, "EvalFile (bucketed)")
                .map(Network::Bucketed)
        } else if bytes.len() >= NETWORK_SIZE {
            load_struct::<NetworkPlain>(bytes, "EvalFile").map(Network::Plain)
        } else {
            Err(format!(
                "EvalFile too small: got {} bytes, expected at least {NETWORK_SIZE}",
                bytes.len()
            ))
        }
    }

    /// Number of output buckets in this architecture (1 for plain nets).
    #[inline]
    pub fn output_buckets(&self) -> usize {
        match self {
            Network::Plain(_)
            | Network::PlainLarge(_)
            | Network::PlainHuge(_)
            | Network::Threats(_)
            | Network::ThreatsLarge(_)
            | Network::CompactThreats(_) => 1,
            Network::Bucketed(_) | Network::InputBucketed(_) => OUTPUT_BUCKETS,
        }
    }

    /// Hidden-layer width of this architecture (128 or 256).
    #[inline]
    pub fn hidden_size(&self) -> usize {
        match self {
            Network::PlainHuge(_) => HIDDEN_SIZE_HUGE,
            Network::PlainLarge(_) | Network::ThreatsLarge(_) => HIDDEN_SIZE_LARGE,
            _ => HIDDEN_SIZE,
        }
    }

    /// True for the 512-wide plain network.
    #[inline]
    pub fn is_huge(&self) -> bool {
        matches!(self, Network::PlainHuge(_))
    }

    /// True for the 256-wide plain/threat networks.
    #[inline]
    pub fn is_large(&self) -> bool {
        matches!(self, Network::PlainLarge(_) | Network::ThreatsLarge(_))
    }

    /// True for king-bucketed input features (`ChessBucketsMirrored`).
    #[inline]
    pub fn has_input_buckets(&self) -> bool {
        matches!(self, Network::InputBucketed(_))
    }

    /// True for threat-augmented inputs (`768 + 59,808` or `768 + 3,840`).
    #[inline]
    pub fn has_threats(&self) -> bool {
        matches!(
            self,
            Network::Threats(_) | Network::ThreatsLarge(_) | Network::CompactThreats(_)
        )
    }

    /// True for the compact (3,840-input) threat block.
    #[inline]
    pub fn compact_threats(&self) -> bool {
        matches!(self, Network::CompactThreats(_))
    }

    #[inline]
    pub fn feature_weights(&self) -> &[Accumulator] {
        match self {
            Network::Plain(n) => &n.feature_weights,
            Network::Bucketed(n) => &n.feature_weights,
            Network::InputBucketed(n) => &n.feature_weights,
            Network::Threats(n) => &n.feature_weights,
            Network::CompactThreats(n) => &n.feature_weights,
            Network::PlainLarge(_) | Network::PlainHuge(_) | Network::ThreatsLarge(_) => &[],
        }
    }

    /// Feature weights of the 512-wide network (`&[]` for other variants).
    #[inline]
    pub fn feature_weights_huge(&self) -> &[AccumulatorHuge] {
        match self {
            Network::PlainHuge(n) => &n.feature_weights,
            _ => &[],
        }
    }

    /// Feature weights of the 256-wide networks (`&[]` for other variants).
    #[inline]
    pub fn feature_weights_large(&self) -> &[AccumulatorLarge] {
        match self {
            Network::PlainLarge(n) => &n.feature_weights,
            Network::ThreatsLarge(n) => &n.feature_weights,
            _ => &[],
        }
    }

    #[inline]
    pub fn feature_bias(&self) -> &Accumulator {
        match self {
            Network::Plain(n) => &n.feature_bias,
            Network::Bucketed(n) => &n.feature_bias,
            Network::InputBucketed(n) => &n.feature_bias,
            Network::Threats(n) => &n.feature_bias,
            Network::CompactThreats(n) => &n.feature_bias,
            Network::PlainLarge(_) | Network::PlainHuge(_) | Network::ThreatsLarge(_) => {
                panic!("large network has no 128-wide accumulator")
            }
        }
    }

    #[inline]
    pub fn feature_bias_huge(&self) -> &AccumulatorHuge {
        match self {
            Network::PlainHuge(n) => &n.feature_bias,
            _ => panic!("not a 512-wide network"),
        }
    }

    #[inline]
    pub fn feature_bias_large(&self) -> &AccumulatorLarge {
        match self {
            Network::PlainLarge(n) => &n.feature_bias,
            Network::ThreatsLarge(n) => &n.feature_bias,
            _ => panic!("not a large network"),
        }
    }

    /// Builds both 256-wide perspective accumulators from scratch for `board`.
    #[inline]
    pub fn init_accumulators_large(&self, board: &Board, out: &mut [AccumulatorLarge; 2]) {
        if !self.is_large() {
            return;
        }
        for perspective in [Color::White, Color::Black] {
            self.refresh_perspective_large(board, perspective, &mut out[perspective as usize]);
        }
    }

    /// Rebuilds one 256-wide perspective accumulator from scratch for `board`.
    #[inline]
    pub fn refresh_perspective_large(
        &self,
        board: &Board,
        perspective: Color,
        acc: &mut AccumulatorLarge,
    ) {
        if !self.is_large() {
            return;
        }
        if self.has_threats() {
            let rels = threats::relations(board);
            self.refresh_perspective_large_with_rels(board, perspective, &rels, acc);
        } else {
            self.refresh_perspective_large_with_rels(board, perspective, &[], acc);
        }
    }

    /// Rebuilds one 256-wide perspective accumulator from scratch, reusing
    /// precomputed physical threat relations (ignored for non-threat nets).
    pub fn refresh_perspective_large_with_rels(
        &self,
        board: &Board,
        perspective: Color,
        rels: &[u32],
        acc: &mut AccumulatorLarge,
    ) {
        let weights = self.feature_weights_large();
        if weights.is_empty() {
            return;
        }
        *acc = *self.feature_bias_large();
        for color in [Color::White, Color::Black] {
            let own = color == perspective;
            for piece in [
                Piece::Pawn,
                Piece::Knight,
                Piece::Bishop,
                Piece::Rook,
                Piece::Queen,
                Piece::King,
            ] {
                for sq in board.colored_pieces(color, piece) {
                    let idx = Self::feature_index(perspective, own, piece, sq);
                    acc.add_row(&weights[idx].vals);
                }
            }
        }
        if self.has_threats() {
            let king = board.king(perspective);
            for &rel in rels {
                let idx = threats::index_for_perspective(rel, perspective, king);
                if idx < threats::DIMENSIONS {
                    acc.add_row(&weights[threats::OFFSET + idx].vals);
                }
            }
        }
    }

    /// Builds both 512-wide perspective accumulators from scratch for `board`.
    #[inline]
    pub fn init_accumulators_huge(&self, board: &Board, out: &mut [AccumulatorHuge; 2]) {
        if !self.is_huge() {
            return;
        }
        for perspective in [Color::White, Color::Black] {
            self.refresh_perspective_huge(board, perspective, &mut out[perspective as usize]);
        }
    }

    /// Rebuilds one 512-wide perspective accumulator from scratch for `board`.
    pub fn refresh_perspective_huge(
        &self,
        board: &Board,
        perspective: Color,
        acc: &mut AccumulatorHuge,
    ) {
        let weights = self.feature_weights_huge();
        if weights.is_empty() {
            return;
        }
        *acc = *self.feature_bias_huge();
        for color in [Color::White, Color::Black] {
            let own = color == perspective;
            for piece in [
                Piece::Pawn,
                Piece::Knight,
                Piece::Bishop,
                Piece::Rook,
                Piece::Queen,
                Piece::King,
            ] {
                for sq in board.colored_pieces(color, piece) {
                    let idx = Self::feature_index(perspective, own, piece, sq);
                    acc.add_row(&weights[idx].vals);
                }
            }
        }
    }

    #[inline(always)]
    fn output_head_large(&self) -> (&[i16], i16) {
        match self {
            Network::PlainLarge(n) => (&n.output_weights, n.output_bias),
            Network::ThreatsLarge(n) => (&n.output_weights, n.output_bias),
            _ => unreachable!(),
        }
    }

    /// Quantized forward pass for the 256-wide plain/threat networks.
    #[inline(always)]
    pub fn evaluate_large(&self, us: &AccumulatorLarge, them: &AccumulatorLarge) -> i32 {
        let (weights, bias) = self.output_head_large();
        let mut output: i32 = 0;
        for (&input, &weight) in us.vals.iter().zip(weights[..HIDDEN_SIZE_LARGE].iter()) {
            output += screlu(input) * i32::from(weight);
        }
        for (&input, &weight) in them.vals.iter().zip(weights[HIDDEN_SIZE_LARGE..].iter()) {
            output += screlu(input) * i32::from(weight);
        }
        finish_eval(output, bias)
    }

    /// AVX2 forward pass for the 256-wide plain/threat networks.
    #[cfg(target_feature = "avx2")]
    #[inline(always)]
    pub fn evaluate_fast_large(&self, us: &AccumulatorLarge, them: &AccumulatorLarge) -> i32 {
        let (weights, bias) = self.output_head_large();
        let mut output = dot_screlu_avx2(&us.vals, &weights[..HIDDEN_SIZE_LARGE]);
        output = output.wrapping_add(dot_screlu_avx2(&them.vals, &weights[HIDDEN_SIZE_LARGE..]));
        finish_eval(output, bias)
    }

    /// Quantized forward pass for the 512-wide plain network.
    #[inline(always)]
    pub fn evaluate_huge(&self, us: &AccumulatorHuge, them: &AccumulatorHuge) -> i32 {
        let Network::PlainHuge(n) = self else { unreachable!() };
        let mut output: i32 = 0;
        for (&input, &weight) in us.vals.iter().zip(n.output_weights[..HIDDEN_SIZE_HUGE].iter()) {
            output += screlu(input) * i32::from(weight);
        }
        for (&input, &weight) in them.vals.iter().zip(n.output_weights[HIDDEN_SIZE_HUGE..].iter()) {
            output += screlu(input) * i32::from(weight);
        }
        finish_eval(output, n.output_bias)
    }

    /// AVX2 forward pass for the 512-wide plain network.
    #[cfg(target_feature = "avx2")]
    #[inline(always)]
    pub fn evaluate_fast_huge(&self, us: &AccumulatorHuge, them: &AccumulatorHuge) -> i32 {
        let Network::PlainHuge(n) = self else { unreachable!() };
        let mut output = dot_screlu_avx2(&us.vals, &n.output_weights[..HIDDEN_SIZE_HUGE]);
        output = output.wrapping_add(dot_screlu_avx2(
            &them.vals,
            &n.output_weights[HIDDEN_SIZE_HUGE..],
        ));
        finish_eval(output, n.output_bias)
    }

    /// King-bucket index and horizontal-flip mask for `perspective`, matching
    /// bullet's `ChessBucketsMirrored`:
    /// - the king square is oriented to the perspective's own side (rank flip
    ///   for Black), then bucketed by `rank * 4 + mirrored_file`;
    /// - when the oriented king sits on files e..h the feature's file bits are
    ///   mirrored horizontally (`flip = 7`).
    #[inline(always)]
    pub fn input_bucket(board: &Board, perspective: Color) -> (usize, usize) {
        let ksq = board.king(perspective) as usize;
        let oriented = if perspective == Color::Black { ksq ^ 56 } else { ksq };
        let file = oriented & 7;
        let rank = oriented >> 3;
        let bucket = BUCKET_LAYOUT[rank * 4 + MIRROR_FILE[file]];
        let flip = if file > 3 { 7 } else { 0 };
        (bucket, flip)
    }

    /// Returns `(feature_offset, flip_mask)` to apply to `feature_index` for
    /// `perspective`; `(0, 0)` for networks without input buckets.
    #[inline(always)]
    pub fn input_offset(&self, board: &Board, perspective: Color) -> (usize, usize) {
        if self.has_input_buckets() {
            let (bucket, flip) = Self::input_bucket(board, perspective);
            (bucket * INPUTS, flip)
        } else {
            (0, 0)
        }
    }

    /// Rebuilds one perspective accumulator from scratch for `board`.
    #[inline]
    pub fn refresh_perspective(&self, board: &Board, perspective: Color, acc: &mut Accumulator) {
        if self.has_threats() {
            let rels = threats::relations(board);
            self.refresh_perspective_with_rels(board, perspective, &rels, acc);
        } else {
            self.refresh_perspective_with_rels(board, perspective, &[], acc);
        }
    }

    /// Rebuilds one perspective accumulator from scratch, reusing precomputed
    /// physical threat relations (ignored for non-threat nets).
    #[inline]
    pub fn refresh_perspective_with_rels(
        &self,
        board: &Board,
        perspective: Color,
        rels: &[u32],
        acc: &mut Accumulator,
    ) {
        *acc = *self.feature_bias();
        let (offset, flip) = self.input_offset(board, perspective);
        for color in [Color::White, Color::Black] {
            let own = color == perspective;
            for piece in [
                Piece::Pawn,
                Piece::Knight,
                Piece::Bishop,
                Piece::Rook,
                Piece::Queen,
                Piece::King,
            ] {
                for sq in board.colored_pieces(color, piece) {
                    let idx = offset + (Self::feature_index(perspective, own, piece, sq) ^ flip);
                    acc.add_feature(idx, self);
                }
            }
        }
        if self.has_threats() {
            let king = board.king(perspective);
            let compact = self.compact_threats();
            let dim = if compact { threats::COMPACT_DIMENSIONS } else { threats::DIMENSIONS };
            for &rel in rels {
                let idx = if compact {
                    threats::index_compact_for_perspective(rel, perspective, king)
                } else {
                    threats::index_for_perspective(rel, perspective, king)
                };
                if idx < dim {
                    acc.add_feature(threats::OFFSET + idx, self);
                }
            }
        }
    }

    /// Feature index for one piece, from the given perspective.
    ///
    /// Equivalent to bullet's `Chess768` mapping: per perspective the board is
    /// rank-mirrored for Black; own pieces occupy `0..384`, opponent pieces
    /// `384..768`; within a half the order is piece type (P,N,B,R,Q,K) * 64 + square.
    #[inline(always)]
    pub fn feature_index(perspective: Color, own: bool, piece: Piece, sq: Square) -> usize {
        let sq = sq as usize;
        let mirrored = if perspective == Color::Black { sq ^ 56 } else { sq };
        let half = if own { 0 } else { 384 };
        half + (piece as usize) * 64 + mirrored
    }

    /// Builds both perspective accumulators from scratch for `board`.
    #[inline]
    pub fn init_accumulators(&self, board: &Board, out: &mut [Accumulator; 2]) {
        for perspective in [Color::White, Color::Black] {
            self.refresh_perspective(board, perspective, &mut out[perspective as usize]);
        }
    }

    #[inline(always)]
    fn output_head(&self, board: &Board) -> (&[i16], i16) {
        match self {
            Network::Plain(n) => (&n.output_weights, n.output_bias),
            Network::Bucketed(n) => {
                let bucket = output_bucket(board);
                let start = bucket * 2 * HIDDEN_SIZE;
                (&n.output_weights[start..start + 2 * HIDDEN_SIZE], n.output_bias[bucket])
            }
            Network::InputBucketed(n) => {
                let bucket = output_bucket(board);
                let start = bucket * 2 * HIDDEN_SIZE;
                (&n.output_weights[start..start + 2 * HIDDEN_SIZE], n.output_bias[bucket])
            }
            Network::PlainLarge(n) => (&n.output_weights, n.output_bias),
            Network::PlainHuge(n) => (&n.output_weights, n.output_bias),
            Network::Threats(n) => (&n.output_weights, n.output_bias),
            Network::ThreatsLarge(n) => (&n.output_weights, n.output_bias),
            Network::CompactThreats(n) => (&n.output_weights, n.output_bias),
        }
    }

    /// Returns true when the packed AVX2 forward pass is bit-exact for this
    /// network. The fast path multiplies `y * weight` in i16 before the
    /// pairwise `madd`, which is only exact when `|weight| <= 128` (so that
    /// `255 * weight` and the signed i32 accumulation both stay in range).
    #[inline]
    pub fn can_fast_eval(&self) -> bool {
        #[cfg(target_feature = "avx2")]
        {
            let weights: &[i16] = match self {
                Network::Plain(n) => &n.output_weights,
                Network::Bucketed(n) => &n.output_weights,
                Network::InputBucketed(n) => &n.output_weights,
                Network::PlainLarge(n) => &n.output_weights,
                Network::PlainHuge(n) => &n.output_weights,
                Network::Threats(n) => &n.output_weights,
                Network::ThreatsLarge(n) => &n.output_weights,
                Network::CompactThreats(n) => &n.output_weights,
            };
            weights.iter().all(|&w| (-128..=128).contains(&w))
        }
        #[cfg(not(target_feature = "avx2"))]
        {
            false
        }
    }

    /// Quantized forward pass matching bullet's reference inference.
    #[inline(always)]
    pub fn evaluate(&self, board: &Board, us: &Accumulator, them: &Accumulator) -> i32 {
        let (weights, bias) = self.output_head(board);

        let mut output: i32 = 0;
        for (&input, &weight) in us.vals.iter().zip(&weights[..HIDDEN_SIZE]) {
            output += screlu(input) * i32::from(weight);
        }
        for (&input, &weight) in them.vals.iter().zip(&weights[HIDDEN_SIZE..]) {
            output += screlu(input) * i32::from(weight);
        }

        finish_eval(output, bias)
    }

    /// AVX2 forward pass using `y * w` in i16 and pairwise `vpmaddwd`.
    /// Requires `can_fast_eval()` to have returned true for this network.
    #[cfg(target_feature = "avx2")]
    #[inline(always)]
    pub fn evaluate_fast(&self, board: &Board, us: &Accumulator, them: &Accumulator) -> i32 {
        let (weights, bias) = self.output_head(board);
        let mut output = dot_screlu_avx2(&us.vals, &weights[..HIDDEN_SIZE]);
        output = output.wrapping_add(dot_screlu_avx2(&them.vals, &weights[HIDDEN_SIZE..]));
        finish_eval(output, bias)
    }
}

#[inline(always)]
fn finish_eval(output: i32, bias: i16) -> i32 {
    let mut output = output / i32::from(QA);
    output += i32::from(bias);
    output *= SCALE;
    output /= i32::from(QA) * i32::from(QB);
    output
}

#[cfg(target_feature = "avx2")]
#[inline(always)]
fn dot_screlu_avx2(vals: &[i16], weights: &[i16]) -> i32 {
    use std::arch::x86_64::*;
    debug_assert_eq!(weights.len(), vals.len());
    debug_assert_eq!(vals.len() % 16, 0);
    // SAFETY: AVX2 is enabled at compile time, both slices have the same
    // multiple-of-16 length, and `_mm256_loadu_si256` accepts unaligned addresses.
    unsafe {
        let zero = _mm256_setzero_si256();
        let qa = _mm256_set1_epi16(QA);
        let mut sum = _mm256_setzero_si256();
        let vals_ptr = vals.as_ptr();
        let weights_ptr = weights.as_ptr();
        let n = vals.len();
        let mut i = 0usize;
        while i < n {
            let x = _mm256_loadu_si256(vals_ptr.add(i) as *const __m256i);
            let w = _mm256_loadu_si256(weights_ptr.add(i) as *const __m256i);
            let y = _mm256_min_epi16(qa, _mm256_max_epi16(zero, x));
            let yw = _mm256_mullo_epi16(y, w);
            sum = _mm256_add_epi32(sum, _mm256_madd_epi16(y, yw));
            i += 16;
        }
        let lo = _mm256_castsi256_si128(sum);
        let hi = _mm256_extracti128_si256(sum, 1);
        let s = _mm_add_epi32(lo, hi);
        let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
        let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
        _mm_cvtsi128_si32(s)
    }
}

/// Matches bullet's `MaterialCount::<8>` output bucket selection:
/// `bucket = (pieces - 2) / ceil(32 / 8)`, where `pieces` includes both kings.
#[inline(always)]
fn output_bucket(board: &Board) -> usize {
    let pieces = board.occupied().len() as usize;
    let divisor = 32usize.div_ceil(OUTPUT_BUCKETS);
    ((pieces.saturating_sub(2)) / divisor).min(OUTPUT_BUCKETS - 1)
}

#[inline(always)]
fn screlu(x: i16) -> i32 {
    let y = i32::from(x).clamp(0, i32::from(QA));
    y * y
}

/// Reference evaluation computed from scratch from `board` rather than from
/// incremental accumulators. Used in parity/consistency tests.
pub fn reference_eval(net: &Network, board: &Board) -> i32 {
    let stm = board.side_to_move() as usize;
    if net.is_huge() {
        let mut acc = [AccumulatorHuge::default(); 2];
        net.init_accumulators_huge(board, &mut acc);
        return net.evaluate_huge(&acc[stm], &acc[1 - stm]);
    }
    if net.is_large() {
        let mut acc = [AccumulatorLarge::default(); 2];
        net.init_accumulators_large(board, &mut acc);
        return net.evaluate_large(&acc[stm], &acc[1 - stm]);
    }
    let mut acc = [Accumulator::default(); 2];
    net.init_accumulators(board, &mut acc);
    net.evaluate(board, &acc[stm], &acc[1 - stm])
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Deterministic synthetic network used for consistency tests.
    pub(crate) fn synthetic_network(seed: i64) -> Network {
        let mut buf = vec![0u8; NETWORK_SIZE];
        let mut state = seed as u64 ^ 0x9E37_79B9_7F4A_7C15;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 32) as i32
        };
        // Small i16 weights so accumulation cannot overflow.
        let mut write_i16 = |offset: usize, val: i16| {
            let le = val.to_le_bytes();
            buf[offset] = le[0];
            buf[offset + 1] = le[1];
        };
        let l0w_end = INPUTS * HIDDEN_SIZE * 2;
        let l0b_end = l0w_end + HIDDEN_SIZE * 2;
        let l1w_end = l0b_end + 2 * HIDDEN_SIZE * 2;
        for off in (0..l0w_end).step_by(2) {
            let v = ((next() as u32 % 401) as i32 - 200) as i16;
            write_i16(off, v);
        }
        for off in (l0w_end..l0b_end).step_by(2) {
            let v = ((next() as u32 % 401) as i32 - 200) as i16;
            write_i16(off, v);
        }
        for off in (l0b_end..l1w_end).step_by(2) {
            let v = ((next() as u32 % 121) as i32 - 60) as i16;
            write_i16(off, v);
        }
        write_i16(l1w_end, ((next() as u32 % 2001) as i32 - 1000) as i16);
        Network::from_bytes(&buf).unwrap()
    }

    /// Deterministic synthetic 8-output-bucket network for consistency tests.
    pub fn synthetic_bucketed_network(seed: i64) -> Network {
        let mut buf = vec![0u8; NETWORK_SIZE_BUCKETED];
        let mut state = seed as u64 ^ 0x9E37_79B9_7F4A_7C15;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 32) as i32
        };
        let mut write_i16 = |offset: usize, val: i16| {
            let le = val.to_le_bytes();
            buf[offset] = le[0];
            buf[offset + 1] = le[1];
        };
        let l0w_end = INPUTS * HIDDEN_SIZE * 2;
        let l0b_end = l0w_end + HIDDEN_SIZE * 2;
        let l1w_end = l0b_end + OUTPUT_BUCKETS * 2 * HIDDEN_SIZE * 2;
        for off in (0..l0w_end).step_by(2) {
            write_i16(off, ((next() as u32 % 401) as i32 - 200) as i16);
        }
        for off in (l0w_end..l0b_end).step_by(2) {
            write_i16(off, ((next() as u32 % 401) as i32 - 200) as i16);
        }
        for off in (l0b_end..l1w_end).step_by(2) {
            write_i16(off, ((next() as u32 % 121) as i32 - 60) as i16);
        }
        for i in 0..OUTPUT_BUCKETS {
            write_i16(l1w_end + i * 2, ((next() as u32 % 2001) as i32 - 1000) as i16);
        }
        Network::from_bytes(&buf).unwrap()
    }

    /// Deterministic synthetic 10-input-bucket + 8-output-bucket network.
    pub fn synthetic_input_bucketed_network(seed: i64) -> Network {
        let mut buf = vec![0u8; NETWORK_SIZE_INPUT_BUCKETED];
        let mut state = seed as u64 ^ 0x9E37_79B9_7F4A_7C15;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 32) as i32
        };
        let mut write_i16 = |offset: usize, val: i16| {
            let le = val.to_le_bytes();
            buf[offset] = le[0];
            buf[offset + 1] = le[1];
        };
        let l0w_end = INPUTS_BUCKETED * HIDDEN_SIZE * 2;
        let l0b_end = l0w_end + HIDDEN_SIZE * 2;
        let l1w_end = l0b_end + OUTPUT_BUCKETS * 2 * HIDDEN_SIZE * 2;
        for off in (0..l0w_end).step_by(2) {
            write_i16(off, ((next() as u32 % 401) as i32 - 200) as i16);
        }
        for off in (l0w_end..l0b_end).step_by(2) {
            write_i16(off, ((next() as u32 % 401) as i32 - 200) as i16);
        }
        for off in (l0b_end..l1w_end).step_by(2) {
            write_i16(off, ((next() as u32 % 121) as i32 - 60) as i16);
        }
        for i in 0..OUTPUT_BUCKETS {
            write_i16(l1w_end + i * 2, ((next() as u32 % 2001) as i32 - 1000) as i16);
        }
        Network::from_bytes(&buf).unwrap()
    }

    /// Deterministic synthetic 256-wide plain network.
    pub fn synthetic_network_large(seed: i64) -> Network {
        let mut buf = vec![0u8; NETWORK_SIZE_LARGE];
        let mut state = seed as u64 ^ 0x9E37_79B9_7F4A_7C15;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 32) as i32
        };
        let mut write_i16 = |offset: usize, val: i16| {
            let le = val.to_le_bytes();
            buf[offset] = le[0];
            buf[offset + 1] = le[1];
        };
        let l0w_end = INPUTS * HIDDEN_SIZE_LARGE * 2;
        let l0b_end = l0w_end + HIDDEN_SIZE_LARGE * 2;
        let l1w_end = l0b_end + 2 * HIDDEN_SIZE_LARGE * 2;
        for off in (0..l0w_end).step_by(2) {
            write_i16(off, ((next() as u32 % 401) as i32 - 200) as i16);
        }
        for off in (l0w_end..l0b_end).step_by(2) {
            write_i16(off, ((next() as u32 % 401) as i32 - 200) as i16);
        }
        for off in (l0b_end..l1w_end).step_by(2) {
            write_i16(off, ((next() as u32 % 121) as i32 - 60) as i16);
        }
        write_i16(l1w_end, ((next() as u32 % 2001) as i32 - 1000) as i16);
        Network::from_bytes(&buf).unwrap()
    }

    /// Fills a padded plain-network buffer for `inputs` x `hidden` with small
    /// deterministic weights (small enough that accumulators cannot overflow).
    fn fill_synthetic_plain(buf: &mut [u8], inputs: usize, hidden: usize, seed: i64) {
        let mut state = seed as u64 ^ 0x9E37_79B9_7F4A_7C15;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 32) as i32
        };
        let mut write_i16 = |offset: usize, val: i16| {
            let le = val.to_le_bytes();
            buf[offset] = le[0];
            buf[offset + 1] = le[1];
        };
        let l0w_end = inputs * hidden * 2;
        let l0b_end = l0w_end + hidden * 2;
        let l1w_end = l0b_end + 2 * hidden * 2;
        for off in (0..l0w_end).step_by(2) {
            write_i16(off, ((next() as u32 % 401) as i32 - 200) as i16);
        }
        for off in (l0w_end..l0b_end).step_by(2) {
            write_i16(off, ((next() as u32 % 401) as i32 - 200) as i16);
        }
        for off in (l0b_end..l1w_end).step_by(2) {
            write_i16(off, ((next() as u32 % 121) as i32 - 60) as i16);
        }
        write_i16(l1w_end, ((next() as u32 % 2001) as i32 - 1000) as i16);
    }

    /// Deterministic synthetic 512-wide plain network.
    pub(crate) fn synthetic_network_huge(seed: i64) -> Network {
        let mut buf = vec![0u8; NETWORK_SIZE_HUGE];
        let mut state = seed as u64 ^ 0x9E37_79B9_7F4A_7C15;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 32) as i32
        };
        let mut write_i16 = |offset: usize, val: i16| {
            let le = val.to_le_bytes();
            buf[offset] = le[0];
            buf[offset + 1] = le[1];
        };
        let l0w_end = INPUTS * HIDDEN_SIZE_HUGE * 2;
        let l0b_end = l0w_end + HIDDEN_SIZE_HUGE * 2;
        let l1w_end = l0b_end + 2 * HIDDEN_SIZE_HUGE * 2;
        for off in (0..l0w_end).step_by(2) {
            write_i16(off, ((next() as u32 % 401) as i32 - 200) as i16);
        }
        for off in (l0w_end..l0b_end).step_by(2) {
            write_i16(off, ((next() as u32 % 401) as i32 - 200) as i16);
        }
        for off in (l0b_end..l1w_end).step_by(2) {
            write_i16(off, ((next() as u32 % 121) as i32 - 60) as i16);
        }
        write_i16(l1w_end, ((next() as u32 % 2001) as i32 - 1000) as i16);
        Network::from_bytes(&buf).unwrap()
    }

    /// Deterministic synthetic compact-threat network.
    pub(crate) fn synthetic_compact_threats_network(seed: i64) -> Network {
        let mut buf = vec![0u8; NETWORK_SIZE_COMPACT_THREATS];
        fill_synthetic_plain(&mut buf, threats::COMPACT_TOTAL_INPUTS, HIDDEN_SIZE, seed);
        Network::from_bytes(&buf).unwrap()
    }

    /// Deterministic synthetic 128-wide threat-augmented network.
    pub(crate) fn synthetic_threats_network(seed: i64) -> Network {
        let mut buf = vec![0u8; NETWORK_SIZE_THREATS];
        fill_synthetic_plain(&mut buf, threats::TOTAL_INPUTS, HIDDEN_SIZE, seed);
        Network::from_bytes(&buf).unwrap()
    }

    /// Deterministic synthetic 256-wide threat-augmented network.
    pub(crate) fn synthetic_threats_network_large(seed: i64) -> Network {
        let mut buf = vec![0u8; NETWORK_SIZE_THREATS_LARGE];
        fill_synthetic_plain(&mut buf, threats::TOTAL_INPUTS, HIDDEN_SIZE_LARGE, seed);
        Network::from_bytes(&buf).unwrap()
    }

    #[test]
    fn network_layout_matches_export_size() {
        assert_eq!(NETWORK_SIZE, 768 * 128 * 2 + 128 * 2 + 256 * 2 + 2 + 62);
        assert_eq!(
            NETWORK_SIZE_BUCKETED,
            768 * 128 * 2 + 128 * 2 + 8 * 256 * 2 + 16 + 48
        );
        assert_eq!(
            NETWORK_SIZE_INPUT_BUCKETED,
            768 * 10 * 128 * 2 + 128 * 2 + 8 * 256 * 2 + 16 + 48
        );
        assert_eq!(
            NETWORK_SIZE_LARGE,
            768 * 256 * 2 + 256 * 2 + 512 * 2 + 2 + 62
        );
        assert_eq!(
            NETWORK_SIZE_HUGE,
            768 * 512 * 2 + 512 * 2 + 1024 * 2 + 2 + 62
        );
        assert_eq!(synthetic_network_huge(1).hidden_size(), HIDDEN_SIZE_HUGE);
        assert!(synthetic_network_huge(1).is_huge());
        assert_eq!(synthetic_network_huge(1).output_buckets(), 1);
        assert_eq!(
            NETWORK_SIZE_COMPACT_THREATS,
            threats::COMPACT_TOTAL_INPUTS * 128 * 2 + 128 * 2 + 256 * 2 + 2 + 62
        );
        {
            let cn = synthetic_compact_threats_network(1);
            assert!(cn.has_threats());
            assert!(cn.compact_threats());
            assert_eq!(cn.feature_weights().len(), threats::COMPACT_TOTAL_INPUTS);
        }
        assert_eq!(
            NETWORK_SIZE_THREATS,
            threats::TOTAL_INPUTS * 128 * 2 + 128 * 2 + 256 * 2 + 2 + 62
        );
        assert_eq!(
            NETWORK_SIZE_THREATS_LARGE,
            threats::TOTAL_INPUTS * 256 * 2 + 256 * 2 + 512 * 2 + 2 + 62
        );
        assert_eq!(synthetic_network_large(1).hidden_size(), HIDDEN_SIZE_LARGE);
        assert!(synthetic_network_large(1).is_large());
        {
            let tn = synthetic_threats_network(1);
            assert!(tn.has_threats());
            assert!(!tn.is_large());
            assert_eq!(tn.hidden_size(), HIDDEN_SIZE);
            assert_eq!(tn.output_buckets(), 1);
            assert_eq!(tn.feature_weights().len(), threats::TOTAL_INPUTS);
        }
        {
            let tnl = synthetic_threats_network_large(1);
            assert!(tnl.has_threats());
            assert!(tnl.is_large());
            assert_eq!(tnl.hidden_size(), HIDDEN_SIZE_LARGE);
            assert_eq!(tnl.output_buckets(), 1);
            assert_eq!(tnl.feature_weights_large().len(), threats::TOTAL_INPUTS);
        }
        assert_eq!(std::mem::align_of::<NetworkPlain>(), 64);
        assert_eq!(std::mem::align_of::<NetworkBucketed>(), 64);
        assert_eq!(std::mem::align_of::<NetworkInputBucketed>(), 64);
        assert_eq!(std::mem::align_of::<Accumulator>(), 64);
        assert_eq!(synthetic_network(1).output_buckets(), 1);
        assert_eq!(synthetic_bucketed_network(1).output_buckets(), OUTPUT_BUCKETS);
        assert!(synthetic_input_bucketed_network(1).has_input_buckets());
        assert_eq!(synthetic_input_bucketed_network(1).output_buckets(), OUTPUT_BUCKETS);
        // Material bucket boundaries: 2..=5 pieces -> bucket 0, 30..=32 -> bucket 7.
        let empty: Board = "4k3/8/8/8/8/8/8/4K3 w - - 0 1".parse().unwrap();
        assert_eq!(output_bucket(&empty), 0);
        let full: Board = Board::startpos();
        assert_eq!(output_bucket(&full), 7);
    }

    #[cfg(target_feature = "avx2")]
    fn assert_fast_eval_parity(net: &Network) {
        let fens = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        ];
        for fen in fens {
            let board: Board = fen.parse().unwrap();
            let mut acc = [Accumulator::default(); 2];
            net.init_accumulators(&board, &mut acc);
            let stm = board.side_to_move() as usize;
            assert_eq!(
                net.evaluate_fast(&board, &acc[stm], &acc[1 - stm]),
                net.evaluate(&board, &acc[stm], &acc[1 - stm])
            );
        }
    }

    #[cfg(target_feature = "avx2")]
    fn assert_fast_eval_parity_large(net: &Network) {
        let fens = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        ];
        for fen in fens {
            let board: Board = fen.parse().unwrap();
            let mut acc = [AccumulatorLarge::default(); 2];
            net.init_accumulators_large(&board, &mut acc);
            let stm = board.side_to_move() as usize;
            assert_eq!(
                net.evaluate_fast_large(&acc[stm], &acc[1 - stm]),
                net.evaluate_large(&acc[stm], &acc[1 - stm])
            );
        }
    }

    #[cfg(target_feature = "avx2")]
    fn set_boundary_weights(net: &mut Network) {
        let all_weights: &mut [i16] = match net {
            Network::Plain(n) => &mut n.output_weights,
            Network::Bucketed(n) => &mut n.output_weights,
            Network::InputBucketed(n) => &mut n.output_weights,
            Network::PlainLarge(n) => &mut n.output_weights,
            Network::PlainHuge(n) => &mut n.output_weights,
            Network::Threats(n) => &mut n.output_weights,
            Network::ThreatsLarge(n) => &mut n.output_weights,
            Network::CompactThreats(n) => &mut n.output_weights,
        };
        for (i, w) in all_weights.iter_mut().enumerate() {
            *w = if i % 2 == 0 { 128 } else { -128 };
        }
    }

    #[cfg(target_feature = "avx2")]
    #[test]
    fn fast_eval_matches_generic_eval() {
        {
            let net = synthetic_network(7);
            assert!(net.can_fast_eval());
            assert_fast_eval_parity(&net);
        }
        {
            let net = synthetic_bucketed_network(11);
            assert!(net.can_fast_eval());
            assert_fast_eval_parity(&net);
        }
        {
            let net = synthetic_threats_network(13);
            assert!(net.can_fast_eval());
            assert_fast_eval_parity(&net);
        }
        {
            let net = synthetic_compact_threats_network(23);
            assert!(net.can_fast_eval());
            assert_fast_eval_parity(&net);
        }
        {
            let net = synthetic_network_huge(19);
            assert!(net.can_fast_eval());
            let fens = [
                "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
                "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1",
            ];
            for fen in fens {
                let board: Board = fen.parse().unwrap();
                let mut acc = [AccumulatorHuge::default(); 2];
                net.init_accumulators_huge(&board, &mut acc);
                let stm = board.side_to_move() as usize;
                assert_eq!(
                    net.evaluate_fast_huge(&acc[stm], &acc[1 - stm]),
                    net.evaluate_huge(&acc[stm], &acc[1 - stm])
                );
            }
        }
        {
            let net = synthetic_threats_network_large(17);
            assert!(net.can_fast_eval());
            assert_fast_eval_parity_large(&net);
        }

        // Boundary weights: |w| == 128 stays exact, 129 disables the fast path.
        {
            let mut net = synthetic_network(3);
            set_boundary_weights(&mut net);
            assert!(net.can_fast_eval());
            assert_fast_eval_parity(&net);
            if let Network::Plain(n) = &mut net {
                n.output_weights[HIDDEN_SIZE - 1] = 129;
            }
            assert!(!net.can_fast_eval());
        }
        {
            let mut net = synthetic_bucketed_network(5);
            set_boundary_weights(&mut net);
            assert!(net.can_fast_eval());
            assert_fast_eval_parity(&net);
            if let Network::Bucketed(n) = &mut net {
                n.output_weights[HIDDEN_SIZE - 1] = 129;
            }
            assert!(!net.can_fast_eval());
        }
    }

    #[test]
    fn bucketed_eval_matches_reference_after_updates() {
        let net = synthetic_bucketed_network(99);
        let mut board: Board =
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"
                .parse()
                .unwrap();
        let mut acc = [Accumulator::default(); 2];
        net.init_accumulators(&board, &mut acc);
        for uci in ["d5e6", "e7e6", "e1g1"] {
            let mv = cozy_chess::util::parse_uci_move(&board, uci).unwrap();
            let parent = board.clone();
            board.play_unchecked(mv);
            let us = parent.side_to_move();
            let them = !us;
            let moved = parent.piece_on(mv.from).unwrap();
            let is_castle = parent.color_on(mv.to) == Some(us);
            let change = |acc: &mut [Accumulator; 2], color: Color, piece: Piece, sq: Square, add: bool| {
                for p in [Color::White, Color::Black] {
                    let idx = Network::feature_index(p, color == p, piece, sq);
                    if add {
                        acc[p as usize].add_feature(idx, &net);
                    } else {
                        acc[p as usize].remove_feature(idx, &net);
                    }
                }
            };
            if is_castle {
                let (kf, rf) = if mv.from.file() < mv.to.file() {
                    (cozy_chess::File::G, cozy_chess::File::F)
                } else {
                    (cozy_chess::File::C, cozy_chess::File::D)
                };
                let rank = mv.from.rank();
                change(&mut acc, us, Piece::King, mv.from, false);
                change(&mut acc, us, Piece::King, Square::new(kf, rank), true);
                change(&mut acc, us, Piece::Rook, mv.to, false);
                change(&mut acc, us, Piece::Rook, Square::new(rf, rank), true);
            } else {
                if let Some(victim) = parent.piece_on(mv.to) {
                    change(&mut acc, them, victim, mv.to, false);
                }
                let placed = mv.promotion.unwrap_or(moved);
                change(&mut acc, us, moved, mv.from, false);
                change(&mut acc, us, placed, mv.to, true);
            }
            let stm = board.side_to_move() as usize;
            assert_eq!(
                net.evaluate(&board, &acc[stm], &acc[1 - stm]),
                reference_eval(&net, &board),
                "after {uci}"
            );
        }
    }

    #[test]
    fn incremental_matches_reference() {
        let net = synthetic_network(42);
        let mut board: Board =
            "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4".parse().unwrap();
        let mut acc = [Accumulator::default(); 2];
        net.init_accumulators(&board, &mut acc);

        // Play a short sequence and verify from-scratch parity after each move.
        let line = ["d2d3", "f8c5", "c2c3", "g8f6", "e1g1", "d7d6", "c1g5", "h7h6", "g5h6", "g7h6"];
        for uci in line {
            let mv = cozy_chess::util::parse_uci_move(&board, uci).unwrap();
            let parent = board.clone();
            // Incremental update of both accumulators, mirroring search.rs.
            board.play_unchecked(mv);
            // Recompute by updating features manually for the two changed sides.
            let us = parent.side_to_move();
            let them = !us;
            let moved = parent.piece_on(mv.from).unwrap();
            let is_castle = parent.color_on(mv.to) == Some(us);
            let change = |acc: &mut [Accumulator; 2], color: Color, piece: Piece, sq: Square, add: bool| {
                for p in [Color::White, Color::Black] {
                    let idx = Network::feature_index(p, color == p, piece, sq);
                    if add {
                        acc[p as usize].add_feature(idx, &net);
                    } else {
                        acc[p as usize].remove_feature(idx, &net);
                    }
                }
            };
            if is_castle {
                let (kf, rf) = if mv.from.file() < mv.to.file() {
                    (cozy_chess::File::G, cozy_chess::File::F)
                } else {
                    (cozy_chess::File::C, cozy_chess::File::D)
                };
                let rank = mv.from.rank();
                change(&mut acc, us, Piece::King, mv.from, false);
                change(&mut acc, us, Piece::King, Square::new(kf, rank), true);
                change(&mut acc, us, Piece::Rook, mv.to, false);
                change(&mut acc, us, Piece::Rook, Square::new(rf, rank), true);
            } else {
                if let Some(victim) = parent.piece_on(mv.to) {
                    change(&mut acc, them, victim, mv.to, false);
                } else if moved == Piece::Pawn && mv.from.file() != mv.to.file() {
                    let cap = Square::new(mv.to.file(), mv.from.rank());
                    change(&mut acc, them, Piece::Pawn, cap, false);
                }
                let placed = mv.promotion.unwrap_or(moved);
                change(&mut acc, us, moved, mv.from, false);
                change(&mut acc, us, placed, mv.to, true);
            }
            let stm = board.side_to_move() as usize;
            assert_eq!(
                net.evaluate(&board, &acc[stm], &acc[1 - stm]),
                reference_eval(&net, &board),
                "after {uci}"
            );
        }
    }

    /// Regression check for a capture line from a sharp middlegame position.
    #[test]
    fn incremental_matches_reference_sharp_capture() {
        let net = synthetic_network(11);
        let mut board: Board =
            "r3kb1r/2p1qppp/p1npbn2/1p2p1B1/4P3/1B1P1N1P/PPP2PP1/RN1QK2R w KQkq - 3 9"
                .parse()
                .unwrap();
        let mut acc = [Accumulator::default(); 2];
        net.init_accumulators(&board, &mut acc);
        for uci in ["b3d5", "e6d5", "g5f6", "e7f6"] {
            let mv = cozy_chess::util::parse_uci_move(&board, uci).unwrap();
            let parent = board.clone();
            board.play_unchecked(mv);
            let us = parent.side_to_move();
            let them = !us;
            let moved = parent.piece_on(mv.from).unwrap();
            let change = |acc: &mut [Accumulator; 2], color: Color, piece: Piece, sq: Square, add: bool| {
                for p in [Color::White, Color::Black] {
                    let idx = Network::feature_index(p, color == p, piece, sq);
                    if add {
                        acc[p as usize].add_feature(idx, &net);
                    } else {
                        acc[p as usize].remove_feature(idx, &net);
                    }
                }
            };
            if let Some(victim) = parent.piece_on(mv.to) {
                change(&mut acc, them, victim, mv.to, false);
            }
            let placed = mv.promotion.unwrap_or(moved);
            change(&mut acc, us, moved, mv.from, false);
            change(&mut acc, us, placed, mv.to, true);
            let stm = board.side_to_move() as usize;
            assert_eq!(
                net.evaluate(&board, &acc[stm], &acc[1 - stm]),
                reference_eval(&net, &board),
                "after {uci}"
            );
        }
    }

    /// Same incremental check, but exercising castling, en passant and promotion.
    #[test]
    fn incremental_matches_reference_special_moves() {
        let net = synthetic_network(7);
        let lines: [(&str, &[&str]); 4] = [
            // White and Black both castle.
            (
                "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
                &["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8c5", "e1g1", "g8f6", "d2d3", "d7d6", "c1g5", "c8g4", "h2h3", "e8g8"],
            ),
            // En passant capture.
            (
                "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
                &["e5f6"],
            ),
            // Promotion (queen) and promotion with capture.
            (
                "8/P6k/8/8/8/8/8/K7 w - - 0 1",
                &["a7a8q"],
            ),
            (
                "1r5k/P7/8/8/8/8/8/K7 w - - 0 1",
                &["a7b8n"],
            ),
        ];
        for (fen, line) in lines {
            let mut board: Board = fen.parse().unwrap();
            let mut acc = [Accumulator::default(); 2];
            net.init_accumulators(&board, &mut acc);
            for uci in line {
                let mv = cozy_chess::util::parse_uci_move(&board, uci).unwrap();
                let parent = board.clone();
                board.play_unchecked(mv);
                let us = parent.side_to_move();
                let them = !us;
                let moved = parent.piece_on(mv.from).unwrap();
                let is_castle = parent.color_on(mv.to) == Some(us);
                let change = |acc: &mut [Accumulator; 2], color: Color, piece: Piece, sq: Square, add: bool| {
                    for p in [Color::White, Color::Black] {
                        let idx = Network::feature_index(p, color == p, piece, sq);
                        if add {
                            acc[p as usize].add_feature(idx, &net);
                        } else {
                            acc[p as usize].remove_feature(idx, &net);
                        }
                    }
                };
                if is_castle {
                    let (kf, rf) = if mv.from.file() < mv.to.file() {
                        (cozy_chess::File::G, cozy_chess::File::F)
                    } else {
                        (cozy_chess::File::C, cozy_chess::File::D)
                    };
                    let rank = mv.from.rank();
                    change(&mut acc, us, Piece::King, mv.from, false);
                    change(&mut acc, us, Piece::King, Square::new(kf, rank), true);
                    change(&mut acc, us, Piece::Rook, mv.to, false);
                    change(&mut acc, us, Piece::Rook, Square::new(rf, rank), true);
                } else {
                    if let Some(victim) = parent.piece_on(mv.to) {
                        change(&mut acc, them, victim, mv.to, false);
                    } else if moved == Piece::Pawn && mv.from.file() != mv.to.file() {
                        let cap = Square::new(mv.to.file(), mv.from.rank());
                        change(&mut acc, them, Piece::Pawn, cap, false);
                    }
                    let placed = mv.promotion.unwrap_or(moved);
                    change(&mut acc, us, moved, mv.from, false);
                    change(&mut acc, us, placed, mv.to, true);
                }
                let stm = board.side_to_move() as usize;
                assert_eq!(
                    net.evaluate(&board, &acc[stm], &acc[1 - stm]),
                    reference_eval(&net, &board),
                    "after {uci} in {fen}"
                );
            }
        }
    }
}
