//! Iterative-deepening alpha-beta search with transposition table,
//! quiescence search and baseline move ordering.
//!
//! All per-node storage is preallocated inside `Searcher` (fixed arrays and
//! pre-sized buffers); no heap allocation happens in the search hot path.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use cozy_chess::{
    get_bishop_moves, get_bishop_rays, get_king_moves, get_knight_moves, get_line_rays,
    get_pawn_attacks, get_pawn_quiets, get_rook_moves, get_rook_rays, BitBoard, Board, Color,
    File, Move, Piece, PieceMoves, Rank, Square,
};

use crate::eval::{self, MATERIAL};
use crate::policy::Policy;
use crate::nnue::{
    Accumulator, AccumulatorHuge, AccumulatorLarge, Network, HIDDEN_SIZE, HIDDEN_SIZE_HUGE,
    HIDDEN_SIZE_LARGE,
};
use crate::syzygy::{Syzygy, TB_WIN};
use crate::threats;
use crate::tt::{
    TranspositionTable, BOUND_EXACT, BOUND_LOWER, BOUND_UPPER, MATE_SCORE, MATE_THRESHOLD,
};

pub const MAX_PLY: usize = 128;
pub const INF: i32 = 32_000;
pub const MAX_MOVES: usize = 256;

pub const NULL_MOVE: Move = Move { from: Square::A1, to: Square::A1, promotion: None };

#[derive(Clone, Copy, Debug, Default)]
pub struct SearchLimits {
    /// Maximum iterative-deepening depth.
    pub depth: Option<u8>,
    /// Hard node limit: abort the current iteration immediately when reached.
    pub nodes: Option<u64>,
    /// Soft node limit: finish the current iteration, then stop.
    pub soft_nodes: Option<u64>,
    /// Fixed time per move in milliseconds.
    pub movetime: Option<u64>,
    pub wtime: Option<u64>,
    pub btime: Option<u64>,
    pub winc: Option<u64>,
    pub binc: Option<u64>,
    pub movestogo: Option<u32>,
    /// Search until `stop` is set (no inherent limits).
    pub infinite: bool,
    /// Extra safety margin subtracted from clock allocations (ms).
    pub move_overhead: u64,
    /// Soft score stop: after completing an iteration at depth >= 4, stop if
    /// `|score| >= threshold`. Used by datagen to cut decided labels short.
    pub score_stop: Option<i32>,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct SearchResult {
    pub best_move: Option<Move>,
    pub score: i32,
    pub depth: u8,
    pub seldepth: u8,
    pub nodes: u64,
    pub time_ms: u64,
}

#[inline(always)]
pub fn pack_move(mv: Move) -> u16 {
    let from = mv.from as u16;
    let to = mv.to as u16;
    let promo = match mv.promotion {
        None => 0u16,
        Some(p) => p as u16 + 1,
    };
    from | (to << 6) | (promo << 12)
}

#[inline(always)]
pub fn unpack_move(v: u16) -> Option<Move> {
    if v == 0 {
        return None;
    }
    let from = Square::index((v & 63) as usize);
    let to = Square::index(((v >> 6) & 63) as usize);
    let promo = (v >> 12) & 7;
    let promotion = if promo == 0 {
        None
    } else if promo <= 6 {
        Some(Piece::index((promo - 1) as usize))
    } else {
        return None;
    };
    Some(Move { from, to, promotion })
}

pub struct Searcher {
    pub tt: TranspositionTable,
    pub net: Option<Arc<Network>>,
    pub syzygy: Option<Arc<Syzygy>>,
    /// Optional learned move-ordering policy (linear model over quiet moves).
    pub policy: Option<Arc<Policy>>,
    /// Use DTZ-aware tablebase scores (prefer faster zeroing, 50-move aware);
    /// when false, fall back to the older WDL-only `TB_WIN - ply` scoring.
    pub use_dtz: bool,
    fast_eval: bool,
    pub print_info: bool,
    /// Keep the TT generation across consecutive `search` calls instead of
    /// starting a fresh generation each time. Useful for self-play, where the
    /// same game continues across searches, so deeper entries from earlier
    /// moves survive hash collisions.
    pub reuse_tt_between_searches: bool,
    stop: Arc<AtomicBool>,
    board: Board,
    board_stack: Box<[Board; MAX_PLY]>,
    key_stack: [u64; MAX_PLY],
    acc_stack: Box<[[Accumulator; 2]; MAX_PLY]>,
    acc_stack_large: Box<[[AccumulatorLarge; 2]; MAX_PLY]>,
    acc_stack_huge: Box<[[AccumulatorHuge; 2]; MAX_PLY]>,
    move_buf: Box<[[Move; MAX_MOVES]; MAX_PLY]>,
    score_buf: Box<[[i32; MAX_MOVES]; MAX_PLY]>,
    meta_buf: Box<[[u8; MAX_MOVES]; MAX_PLY]>,
    killers: [[Move; 2]; MAX_PLY],
    history: [[[i32; 64]; 64]; 2],
    countermove: [[Move; 64]; 64],
    move_stack: [Move; MAX_PLY],
    root_history: Vec<u64>,
    rep_keys: Vec<u64>,
    rep_used: Vec<u8>,
    rep_mask: usize,
    nodes: u64,
    seldepth: u8,
    aborted: bool,
    start: Instant,
    hard_deadline: Option<Instant>,
    soft_deadline: Option<Instant>,
    node_limit: Option<u64>,
    soft_nodes: Option<u64>,
    #[cfg(test)]
    verify_eval: bool,
}

impl Searcher {
    pub fn new(hash_mb: usize) -> Self {
        let boards: Vec<Board> = (0..MAX_PLY).map(|_| Board::startpos()).collect();
        let board_stack: Box<[Board; MAX_PLY]> = boards.into_boxed_slice().try_into().ok().unwrap();
        let acc: Vec<[Accumulator; 2]> = vec![[Accumulator::default(); 2]; MAX_PLY];
        let acc_stack: Box<[[Accumulator; 2]; MAX_PLY]> = acc.into_boxed_slice().try_into().ok().unwrap();
        let acc_l: Vec<[AccumulatorLarge; 2]> = vec![[AccumulatorLarge::default(); 2]; MAX_PLY];
        let acc_stack_large: Box<[[AccumulatorLarge; 2]; MAX_PLY]> =
            acc_l.into_boxed_slice().try_into().ok().unwrap();
        let acc_h: Vec<[AccumulatorHuge; 2]> = vec![[AccumulatorHuge::default(); 2]; MAX_PLY];
        let acc_stack_huge: Box<[[AccumulatorHuge; 2]; MAX_PLY]> =
            acc_h.into_boxed_slice().try_into().ok().unwrap();
        let mv: Vec<[Move; MAX_MOVES]> = vec![[NULL_MOVE; MAX_MOVES]; MAX_PLY];
        let move_buf: Box<[[Move; MAX_MOVES]; MAX_PLY]> = mv.into_boxed_slice().try_into().ok().unwrap();
        let sc: Vec<[i32; MAX_MOVES]> = vec![[0; MAX_MOVES]; MAX_PLY];
        let score_buf: Box<[[i32; MAX_MOVES]; MAX_PLY]> = sc.into_boxed_slice().try_into().ok().unwrap();
        let mt: Vec<[u8; MAX_MOVES]> = vec![[0; MAX_MOVES]; MAX_PLY];
        let meta_buf: Box<[[u8; MAX_MOVES]; MAX_PLY]> = mt.into_boxed_slice().try_into().ok().unwrap();

        Self {
            tt: TranspositionTable::new(hash_mb),
            net: None,
            syzygy: None,
            policy: None,
            use_dtz: true,
            fast_eval: false,
            print_info: false,
            reuse_tt_between_searches: false,
            stop: Arc::new(AtomicBool::new(false)),
            board: Board::startpos(),
            board_stack,
            key_stack: [0; MAX_PLY],
            acc_stack,
            acc_stack_large,
            acc_stack_huge,
            move_buf,
            score_buf,
            meta_buf,
            killers: [[NULL_MOVE; 2]; MAX_PLY],
            history: [[[0; 64]; 64]; 2],
            countermove: [[NULL_MOVE; 64]; 64],
            move_stack: [NULL_MOVE; MAX_PLY],
            root_history: Vec::new(),
            rep_keys: Vec::new(),
            rep_used: Vec::new(),
            rep_mask: 0,
            nodes: 0,
            seldepth: 0,
            aborted: false,
            start: Instant::now(),
            hard_deadline: None,
            soft_deadline: None,
            node_limit: None,
            soft_nodes: None,
            #[cfg(test)]
            verify_eval: false,
        }
    }

    pub fn stop_token(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.stop)
    }

    /// Clears the cooperative stop flag. Must be called before starting a new
    /// search (callers do this in the controlling thread to avoid races).
    pub fn reset_stop(&self) {
        self.stop.store(false, Ordering::Relaxed);
    }

    pub fn set_hash(&mut self, hash_mb: usize) {
        self.tt = TranspositionTable::new(hash_mb);
    }

    pub fn set_network(&mut self, net: Option<Arc<Network>>) {
        self.fast_eval = net.as_deref().is_some_and(Network::can_fast_eval);
        self.net = net;
    }

    pub fn set_syzygy(&mut self, syzygy: Option<Arc<Syzygy>>) {
        self.syzygy = syzygy;
    }

    pub fn set_policy(&mut self, policy: Option<Arc<Policy>>) {
        self.policy = policy;
    }

    /// Tablebase WDL probe for the current position, if within range and loaded.
    #[inline]
    fn probe_tablebase(&self, ply: usize) -> Option<i32> {
        let syzygy = self.syzygy.as_deref()?;
        if self.use_dtz {
            return syzygy.probe_score(&self.board);
        }
        let sign = syzygy.probe_wdl_signum(&self.board)?;
        Some(match sign {
            1 => TB_WIN - ply as i32,
            -1 => -(TB_WIN - ply as i32),
            _ => 0,
        })
    }

    pub fn clear_state(&mut self) {
        self.tt.clear();
        self.killers = [[NULL_MOVE; 2]; MAX_PLY];
        self.history = [[[0; 64]; 64]; 2];
        self.countermove = [[NULL_MOVE; 64]; 64];
        self.move_stack = [NULL_MOVE; MAX_PLY];
        self.root_history.clear();
    }

    pub fn board(&self) -> &Board {
        &self.board
    }

    /// Runs iterative deepening from `board`. `history` contains position
    /// hashes from before `board` (oldest first) for repetition detection.
    pub fn search(&mut self, board: &Board, history: &[u64], limits: &SearchLimits) -> SearchResult {
        self.nodes = 0;
        self.seldepth = 0;
        self.aborted = false;
        self.start = Instant::now();
        if !self.reuse_tt_between_searches {
            self.tt.new_search();
        }
        self.killers = [[NULL_MOVE; 2]; MAX_PLY];
        self.move_stack[0] = NULL_MOVE;
        // Age history slightly to keep ordering fresh between searches.
        for color in &mut self.history {
            for from in color.iter_mut() {
                for entry in from.iter_mut() {
                    *entry >>= 1;
                }
            }
        }
        self.root_history.clear();
        self.root_history.extend_from_slice(history);
        self.build_root_rep_set();

        self.board = board.clone();
        self.board_stack[0] = board.clone();
        self.key_stack[0] = board.hash();
        self.acc_stack[0] = [Accumulator::default(); 2];
        self.acc_stack_large[0] = [AccumulatorLarge::default(); 2];
        self.acc_stack_huge[0] = [AccumulatorHuge::default(); 2];
        if let Some(net) = self.net.as_deref() {
            if net.is_huge() {
                net.init_accumulators_huge(&self.board, &mut self.acc_stack_huge[0]);
            } else if net.is_large() {
                net.init_accumulators_large(&self.board, &mut self.acc_stack_large[0]);
            } else {
                net.init_accumulators(&self.board, &mut self.acc_stack[0]);
            }
        }

        // Time management.
        self.hard_deadline = None;
        self.soft_deadline = None;
        self.node_limit = limits.nodes;
        self.soft_nodes = limits.soft_nodes;

        if let Some(mt) = limits.movetime {
            let hard = mt.saturating_sub(limits.move_overhead.min(mt / 2)).max(1);
            let soft = (hard * 8 / 10).max(1);
            self.soft_deadline = Some(self.start + Duration::from_millis(soft));
            self.hard_deadline = Some(self.start + Duration::from_millis(hard));
        } else if !limits.infinite {
            let stm = board.side_to_move();
            let (time_left, inc) = match stm {
                Color::White => (limits.wtime, limits.winc.unwrap_or(0)),
                Color::Black => (limits.btime, limits.binc.unwrap_or(0)),
            };
            if let Some(t) = time_left {
                let moves_to_go = limits.movestogo.unwrap_or(30).max(1) as u64;
                let base = t / moves_to_go + inc;
                let overhead = limits.move_overhead;
                let hard_alloc = (base.saturating_mul(3)).min(t / 2).max(1);
                let soft_alloc = (base * 6 / 10).max(1);
                let hard = hard_alloc.saturating_sub(overhead.min(hard_alloc / 2)).max(1);
                let soft = soft_alloc.saturating_sub(overhead.min(soft_alloc / 2)).max(1);
                self.soft_deadline = Some(self.start + Duration::from_millis(soft));
                self.hard_deadline = Some(self.start + Duration::from_millis(hard));
            }
        }

        // Root move generation.
        let mut root_count = 0usize;
        {
            let board_ref = &self.board;
            let their_occ = board_ref.colors(!board_ref.side_to_move());
            let moves = &mut self.move_buf[0];
            let metas = &mut self.meta_buf[0];
            board_ref.generate_moves(|pm| {
                let piece = pm.piece;
                for mv in pm {
                    if root_count < MAX_MOVES {
                        let victim = victim_piece(board_ref, mv.to, their_occ);
                        let tactical = victim.is_some()
                            || mv.promotion.is_some()
                            || (piece == Piece::Pawn && mv.from.file() != mv.to.file());
                        moves[root_count] = mv;
                        metas[root_count] = pack_meta(piece, victim, !tactical);
                        root_count += 1;
                    }
                }
                false
            });
        }
        if root_count == 0 {
            return SearchResult {
                best_move: None,
                score: if self.board.checkers().is_empty() { 0 } else { -MATE_SCORE },
                depth: 0,
                seldepth: 0,
                nodes: 0,
                time_ms: 0,
            };
        }

        let root_key = self.board.hash();
        let tt_move = self.tt.probe(root_key, 0).and_then(|p| unpack_move(p.mv));
        let root_stm = self.board.side_to_move() as usize;
        for i in 0..root_count {
            let mv = self.move_buf[0][i];
            let meta = self.meta_buf[0][i];
            self.score_buf[0][i] = score_move_meta(
                root_stm,
                mv,
                meta,
                tt_move,
                &self.killers[0],
                NULL_MOVE,
                &self.history,
                self.policy.as_deref(),
            );
        }
        // Put TT move / best static move first for iteration 1.
        let mut best_idx = 0;
        for i in 1..root_count {
            if self.score_buf[0][i] > self.score_buf[0][best_idx] {
                best_idx = i;
            }
        }
        if best_idx != 0 {
            self.move_buf[0].swap(0, best_idx);
            self.score_buf[0].swap(0, best_idx);
            self.meta_buf[0].swap(0, best_idx);
        }

        let max_depth = limits.depth.unwrap_or(64).min(64);
        let mut best_move = self.move_buf[0][0];
        let mut best_score = 0i32;
        let mut completed_depth = 0u8;

        for depth in 1..=max_depth {
            if self.should_stop_root() {
                break;
            }
            // Aspiration windows: search around the previous iteration score
            // and widen on a fail low/high.
            let mut delta = tune().asp_delta;
            let mut alpha_asp = if depth >= 4 { (best_score - delta).max(-INF) } else { -INF };
            let mut beta_asp = if depth >= 4 { (best_score + delta).min(INF) } else { INF };
            let mut local_best: Option<Move>;
            let mut local_best_idx: usize;
            let mut local_score: i32;
            loop {
                let mut alpha = alpha_asp;
                let beta = beta_asp;
                let mut fail_high = false;
                local_best = None;
                local_best_idx = 0;
                local_score = -INF;

                for i in 0..root_count {
                    if self.should_stop_root() {
                        break;
                    }
                    let mv = self.move_buf[0][i];
                    let meta = self.meta_buf[0][i];
                    self.make_move(0, mv, meta);
                    let score = if i == 0 {
                        -self.negamax(depth as i32 - 1, -beta, -alpha, 1, true)
                    } else {
                        // Principal variation search: null-window scout, then
                        // re-search at full window if it beats alpha.
                        let scout = -self.negamax(depth as i32 - 1, -alpha - 1, -alpha, 1, true);
                        if scout > alpha && !self.aborted {
                            -self.negamax(depth as i32 - 1, -beta, -alpha, 1, true)
                        } else {
                            scout
                        }
                    };
                    self.unmake_move(0);
                    if self.aborted {
                        break;
                    }
                    if score > local_score {
                        local_score = score;
                        local_best = Some(mv);
                        local_best_idx = i;
                    }
                    if score > alpha {
                        alpha = score;
                    }
                    if alpha >= beta {
                        fail_high = true;
                        break;
                    }
                }

                if self.aborted {
                    break;
                }
                if !fail_high && local_score > alpha_asp {
                    break;
                }
                // Fail low or fail high: widen the window around the result.
                delta = (delta * 4).max(120);
                let center = local_score;
                alpha_asp = if center > -INF { (center - delta).max(-INF) } else { -INF };
                beta_asp = if center < INF { (center + delta).min(INF) } else { INF };
            }

            if self.aborted {
                if completed_depth == 0 {
                    if let Some(mv) = local_best {
                        best_move = mv;
                        best_score = local_score;
                    }
                }
                break;
            }
            let Some(mv) = local_best else { break };
            best_move = mv;
            best_score = local_score;
            completed_depth = depth as u8;
            // Keep best move at the front across iterations.
            if local_best_idx != 0 {
                self.move_buf[0].swap(0, local_best_idx);
                self.meta_buf[0].swap(0, local_best_idx);
            }
            self.tt.store(root_key, pack_move(best_move), best_score, depth as i32, BOUND_EXACT, 0);

            if self.print_info {
                let elapsed = self.elapsed_ms();
                let nps = if elapsed > 0 { self.nodes * 1000 / elapsed } else { self.nodes * 1000 };
                println!(
                    "info depth {} seldepth {} score {} nodes {} nps {} hashfull {} time {}",
                    depth,
                    self.seldepth,
                    format_score(best_score),
                    self.nodes,
                    nps,
                    self.tt.hashfull(),
                    elapsed
                );
            }

            // Stop conditions checked between iterations (soft limit).
            if let Some(soft) = self.soft_nodes {
                if self.nodes >= soft {
                    break;
                }
            }
            if let Some(deadline) = self.soft_deadline {
                if Instant::now() >= deadline {
                    break;
                }
            }
            if best_score.abs() > MATE_THRESHOLD {
                break;
            }
            if let Some(threshold) = limits.score_stop {
                if depth >= 4 && best_score.abs() >= threshold {
                    break;
                }
            }
        }

        let time_ms = self.elapsed_ms();
        SearchResult {
            best_move: Some(best_move),
            score: best_score,
            depth: completed_depth,
            seldepth: self.seldepth,
            nodes: self.nodes,
            time_ms,
        }
    }

    #[inline]
    fn elapsed_ms(&self) -> u64 {
        self.start.elapsed().as_millis() as u64
    }

    #[inline]
    fn should_stop_root(&mut self) -> bool {
        if self.aborted {
            return true;
        }
        if let Some(limit) = self.node_limit {
            if self.nodes >= limit {
                self.aborted = true;
                return true;
            }
        }
        if self.stop.load(Ordering::Relaxed) {
            self.aborted = true;
            return true;
        }
        if let Some(deadline) = self.hard_deadline {
            if Instant::now() >= deadline {
                self.aborted = true;
                return true;
            }
        }
        false
    }

    #[inline]
    fn check_stop(&mut self) -> bool {
        if self.aborted {
            return true;
        }
        if let Some(limit) = self.node_limit {
            if self.nodes >= limit {
                self.aborted = true;
                return true;
            }
        }
        if self.nodes & 1023 == 0 {
            if self.stop.load(Ordering::Relaxed) {
                self.aborted = true;
                return true;
            }
            if let Some(deadline) = self.hard_deadline {
                if Instant::now() >= deadline {
                    self.aborted = true;
                    return true;
                }
            }
        }
        false
    }

    #[inline(always)]
    fn evaluate(&self, ply: usize) -> i32 {
        match self.net.as_deref() {
            Some(net) => self.evaluate_net(net, ply),
            None => eval::evaluate(&self.board),
        }
    }

    #[inline(always)]
    fn evaluate_net(&self, net: &Network, ply: usize) -> i32 {
        let stm = self.board.side_to_move() as usize;
        if net.is_huge() {
            let acc = &self.acc_stack_huge[ply];
            #[cfg(target_feature = "avx2")]
            let value = if self.fast_eval {
                net.evaluate_fast_huge(&acc[stm], &acc[1 - stm])
            } else {
                net.evaluate_huge(&acc[stm], &acc[1 - stm])
            };
            #[cfg(not(target_feature = "avx2"))]
            let value = net.evaluate_huge(&acc[stm], &acc[1 - stm]);
            #[cfg(test)]
            if self.verify_eval {
                let reference = crate::nnue::reference_eval(net, &self.board);
                assert_eq!(
                    value, reference,
                    "incremental huge eval mismatch at ply {ply} in {}",
                    self.board
                );
            }
            return value;
        }
        if net.is_large() {
            let acc = &self.acc_stack_large[ply];
            #[cfg(target_feature = "avx2")]
            let value = if self.fast_eval {
                net.evaluate_fast_large(&acc[stm], &acc[1 - stm])
            } else {
                net.evaluate_large(&acc[stm], &acc[1 - stm])
            };
            #[cfg(not(target_feature = "avx2"))]
            let value = net.evaluate_large(&acc[stm], &acc[1 - stm]);
            #[cfg(test)]
            if self.verify_eval {
                let reference = crate::nnue::reference_eval(net, &self.board);
                assert_eq!(
                    value, reference,
                    "incremental large eval mismatch at ply {ply} in {}",
                    self.board
                );
            }
            return value;
        }
        let acc = &self.acc_stack[ply];
        #[cfg(target_feature = "avx2")]
        let value = if self.fast_eval {
            net.evaluate_fast(&self.board, &acc[stm], &acc[1 - stm])
        } else {
            net.evaluate(&self.board, &acc[stm], &acc[1 - stm])
        };
        #[cfg(not(target_feature = "avx2"))]
        let value = net.evaluate(&self.board, &acc[stm], &acc[1 - stm]);
        #[cfg(test)]
        if self.verify_eval {
            let reference = crate::nnue::reference_eval(net, &self.board);
            assert_eq!(
                value, reference,
                "incremental eval mismatch at ply {ply} in {}",
                self.board
            );
        }
        value
    }

    fn build_root_rep_set(&mut self) {
        let need = (self.root_history.len().saturating_mul(2) + 1).max(64).next_power_of_two();
        if self.rep_keys.len() < need {
            self.rep_keys.resize(need, 0);
            self.rep_used.resize(need, 0);
        }
        self.rep_mask = self.rep_keys.len() - 1;
        self.rep_used.fill(0);
        for &key in &self.root_history {
            let mut idx = Self::rep_slot(key) & self.rep_mask;
            loop {
                if self.rep_used[idx] == 0 {
                    self.rep_used[idx] = 1;
                    self.rep_keys[idx] = key;
                    break;
                }
                if self.rep_keys[idx] == key {
                    break;
                }
                idx = (idx + 1) & self.rep_mask;
            }
        }
    }

    #[inline(always)]
    fn rep_slot(key: u64) -> usize {
        (key ^ (key >> 32)).wrapping_mul(0x9E37_79B9_7F4A_7C15) as usize
    }

    #[inline]
    fn root_contains(&self, key: u64) -> bool {
        let mut idx = Self::rep_slot(key) & self.rep_mask;
        loop {
            if self.rep_used[idx] == 0 {
                return false;
            }
            if self.rep_keys[idx] == key {
                return true;
            }
            idx = (idx + 1) & self.rep_mask;
        }
    }

    #[inline]
    fn is_repetition(&self, ply: usize, halfmove_clock: usize) -> bool {
        let key = self.key_stack[ply];
        let mut i = ply as isize - 2;
        let min_i = ply as isize - halfmove_clock as isize;
        while i >= 0 && i >= min_i {
            if self.key_stack[i as usize] == key {
                return true;
            }
            i -= 2;
        }
        // Positions before the search root are only reachable within the
        // halfmove window if it extends past the root itself.
        halfmove_clock > ply && self.root_contains(key)
    }

    #[inline]
    fn insufficient_material(&self) -> bool {
        let b = &self.board;
        if !b.pieces(Piece::Pawn).is_empty()
            || !b.pieces(Piece::Rook).is_empty()
            || !b.pieces(Piece::Queen).is_empty()
        {
            return false;
        }
        let knights = b.pieces(Piece::Knight).len();
        let bishops = b.pieces(Piece::Bishop).len();
        if knights + bishops <= 1 {
            return true;
        }
        if knights == 0 && bishops == 2 {
            let mut it = b.pieces(Piece::Bishop).iter();
            let a = it.next().unwrap() as usize;
            let c = it.next().unwrap() as usize;
            if ((a ^ (a >> 3)) & 1) == ((c ^ (c >> 3)) & 1) {
                return true;
            }
        }
        false
    }

    /// Applies feature changes for `mv` to the accumulators at `ply + 1`.
    ///
    /// The changed features are fused into a single copy-and-update pass per
    /// perspective instead of one read-modify-write pass per feature, which
    /// roughly halves accumulator traffic in the search hot path.
    #[inline]
    fn update_accumulators(
        net: Option<&Network>,
        board: &Board,
        us: Color,
        is_castle: bool,
        prev: &[Accumulator; 2],
        acc_next: &mut [Accumulator; 2],
        mv: Move,
        meta: u8,
    ) {
        let Some(net) = net else { return };

        // At most two removals (capture/castle) and two additions (castle).
        let mut rem = [(Color::White, Piece::Pawn, Square::A1); 2];
        let mut add = [(Color::White, Piece::Pawn, Square::A1); 2];
        let mut nr = 0usize;
        let mut na = 0usize;

        let them = !us;
        let moved = meta_moved(meta);
        let victim = meta_victim(meta);

        if is_castle {
            let (king_file, rook_file) = if mv.from.file() < mv.to.file() {
                (File::G, File::F)
            } else {
                (File::C, File::D)
            };
            let rank = mv.from.rank();
            rem[nr] = (us, Piece::King, mv.from);
            nr += 1;
            add[na] = (us, Piece::King, Square::new(king_file, rank));
            na += 1;
            rem[nr] = (us, Piece::Rook, mv.to);
            nr += 1;
            add[na] = (us, Piece::Rook, Square::new(rook_file, rank));
            na += 1;
        } else {
            if let Some(victim) = victim {
                rem[nr] = (them, victim, mv.to);
                nr += 1;
            } else if moved == Piece::Pawn && mv.from.file() != mv.to.file() {
                // En passant capture.
                let captured_sq = Square::new(mv.to.file(), mv.from.rank());
                rem[nr] = (them, Piece::Pawn, captured_sq);
                nr += 1;
            }
            let placed = mv.promotion.unwrap_or(moved);
            rem[nr] = (us, moved, mv.from);
            nr += 1;
            add[na] = (us, placed, mv.to);
            na += 1;
        }

        let weights = net.feature_weights();
        for perspective in [Color::White, Color::Black] {
            let p = perspective as usize;
            // With king-bucketed inputs, every feature of a perspective
            // changes when its own king moves (or castles): rebuild it.
            if moved == Piece::King && us == perspective && net.has_input_buckets() {
                net.refresh_perspective(board, perspective, &mut acc_next[p]);
                continue;
            }
            // Feature offset + horizontal flip for this perspective's king
            // bucket (`(0, 0)` for non-bucketed networks). `board` is the
            // position after the move; for non-king moves the king square is
            // unchanged so this matches the parent's buckets.
            let (offset, flip) = net.input_offset(board, perspective);
            let r0 = offset
                + (Network::feature_index(perspective, rem[0].0 == perspective, rem[0].1, rem[0].2)
                    ^ flip);
            let a0 = offset
                + (Network::feature_index(perspective, add[0].0 == perspective, add[0].1, add[0].2)
                    ^ flip);
            let r1 = if nr > 1 {
                offset
                    + (Network::feature_index(
                        perspective,
                        rem[1].0 == perspective,
                        rem[1].1,
                        rem[1].2,
                    ) ^ flip)
            } else {
                0
            };
            let a1 = if na > 1 {
                offset
                    + (Network::feature_index(
                        perspective,
                        add[1].0 == perspective,
                        add[1].1,
                        add[1].2,
                    ) ^ flip)
            } else {
                0
            };
            let src = &prev[p].vals;
            let dst = &mut acc_next[p].vals;
            let wr0 = &weights[r0].vals;
            let wa0 = &weights[a0].vals;
            match (nr, na) {
                (1, 1) => {
                    for i in 0..HIDDEN_SIZE {
                        dst[i] = src[i].wrapping_sub(wr0[i]).wrapping_add(wa0[i]);
                    }
                }
                (2, 1) => {
                    let wr1 = &weights[r1].vals;
                    for i in 0..HIDDEN_SIZE {
                        dst[i] = src[i]
                            .wrapping_sub(wr0[i])
                            .wrapping_sub(wr1[i])
                            .wrapping_add(wa0[i]);
                    }
                }
                (1, 2) => {
                    let wa1 = &weights[a1].vals;
                    for i in 0..HIDDEN_SIZE {
                        dst[i] = src[i]
                            .wrapping_sub(wr0[i])
                            .wrapping_add(wa0[i])
                            .wrapping_add(wa1[i]);
                    }
                }
                (2, 2) => {
                    let wr1 = &weights[r1].vals;
                    let wa1 = &weights[a1].vals;
                    for i in 0..HIDDEN_SIZE {
                        dst[i] = src[i]
                            .wrapping_sub(wr0[i])
                            .wrapping_sub(wr1[i])
                            .wrapping_add(wa0[i])
                            .wrapping_add(wa1[i]);
                    }
                }
                _ => unreachable!("unexpected feature change count"),
            }
        }
    }

    /// Incremental accumulator update for the 256-wide plain network.
    #[inline]
    fn update_accumulators_large(
        weights: &[AccumulatorLarge],
        us: Color,
        is_castle: bool,
        prev: &[AccumulatorLarge; 2],
        acc_next: &mut [AccumulatorLarge; 2],
        mv: Move,
        meta: u8,
    ) {
        let mut rem = [(Color::White, Piece::Pawn, Square::A1); 2];
        let mut add = [(Color::White, Piece::Pawn, Square::A1); 2];
        let mut nr = 0usize;
        let mut na = 0usize;

        let them = !us;
        let moved = meta_moved(meta);
        let victim = meta_victim(meta);

        if is_castle {
            let (king_file, rook_file) = if mv.from.file() < mv.to.file() {
                (File::G, File::F)
            } else {
                (File::C, File::D)
            };
            let rank = mv.from.rank();
            rem[nr] = (us, Piece::King, mv.from);
            nr += 1;
            add[na] = (us, Piece::King, Square::new(king_file, rank));
            na += 1;
            rem[nr] = (us, Piece::Rook, mv.to);
            nr += 1;
            add[na] = (us, Piece::Rook, Square::new(rook_file, rank));
            na += 1;
        } else {
            if let Some(victim) = victim {
                rem[nr] = (them, victim, mv.to);
                nr += 1;
            } else if moved == Piece::Pawn && mv.from.file() != mv.to.file() {
                let captured_sq = Square::new(mv.to.file(), mv.from.rank());
                rem[nr] = (them, Piece::Pawn, captured_sq);
                nr += 1;
            }
            let placed = mv.promotion.unwrap_or(moved);
            rem[nr] = (us, moved, mv.from);
            nr += 1;
            add[na] = (us, placed, mv.to);
            na += 1;
        }

        for perspective in [Color::White, Color::Black] {
            let p = perspective as usize;
            let r0 = Network::feature_index(perspective, rem[0].0 == perspective, rem[0].1, rem[0].2);
            let a0 = Network::feature_index(perspective, add[0].0 == perspective, add[0].1, add[0].2);
            let r1 = if nr > 1 {
                Network::feature_index(perspective, rem[1].0 == perspective, rem[1].1, rem[1].2)
            } else {
                0
            };
            let a1 = if na > 1 {
                Network::feature_index(perspective, add[1].0 == perspective, add[1].1, add[1].2)
            } else {
                0
            };
            let src = &prev[p].vals;
            let dst = &mut acc_next[p].vals;
            let wr0 = &weights[r0].vals;
            let wa0 = &weights[a0].vals;
            match (nr, na) {
                (1, 1) => {
                    for i in 0..HIDDEN_SIZE_LARGE {
                        dst[i] = src[i].wrapping_sub(wr0[i]).wrapping_add(wa0[i]);
                    }
                }
                (2, 1) => {
                    let wr1 = &weights[r1].vals;
                    for i in 0..HIDDEN_SIZE_LARGE {
                        dst[i] = src[i]
                            .wrapping_sub(wr0[i])
                            .wrapping_sub(wr1[i])
                            .wrapping_add(wa0[i]);
                    }
                }
                (1, 2) => {
                    let wa1 = &weights[a1].vals;
                    for i in 0..HIDDEN_SIZE_LARGE {
                        dst[i] = src[i]
                            .wrapping_sub(wr0[i])
                            .wrapping_add(wa0[i])
                            .wrapping_add(wa1[i]);
                    }
                }
                (2, 2) => {
                    let wr1 = &weights[r1].vals;
                    let wa1 = &weights[a1].vals;
                    for i in 0..HIDDEN_SIZE_LARGE {
                        dst[i] = src[i]
                            .wrapping_sub(wr0[i])
                            .wrapping_sub(wr1[i])
                            .wrapping_add(wa0[i])
                            .wrapping_add(wa1[i]);
                    }
                }
                _ => unreachable!("unexpected feature change count"),
            }
        }
    }

    /// Incremental accumulator update for the 512-wide plain network.
    #[inline]
    fn update_accumulators_huge(
        weights: &[AccumulatorHuge],
        us: Color,
        is_castle: bool,
        prev: &[AccumulatorHuge; 2],
        acc_next: &mut [AccumulatorHuge; 2],
        mv: Move,
        meta: u8,
    ) {
        let mut rem = [(Color::White, Piece::Pawn, Square::A1); 2];
        let mut add = [(Color::White, Piece::Pawn, Square::A1); 2];
        let mut nr = 0usize;
        let mut na = 0usize;

        let them = !us;
        let moved = meta_moved(meta);
        let victim = meta_victim(meta);

        if is_castle {
            let (king_file, rook_file) = if mv.from.file() < mv.to.file() {
                (File::G, File::F)
            } else {
                (File::C, File::D)
            };
            let rank = mv.from.rank();
            rem[nr] = (us, Piece::King, mv.from);
            nr += 1;
            add[na] = (us, Piece::King, Square::new(king_file, rank));
            na += 1;
            rem[nr] = (us, Piece::Rook, mv.to);
            nr += 1;
            add[na] = (us, Piece::Rook, Square::new(rook_file, rank));
            na += 1;
        } else {
            if let Some(victim) = victim {
                rem[nr] = (them, victim, mv.to);
                nr += 1;
            } else if moved == Piece::Pawn && mv.from.file() != mv.to.file() {
                let captured_sq = Square::new(mv.to.file(), mv.from.rank());
                rem[nr] = (them, Piece::Pawn, captured_sq);
                nr += 1;
            }
            let placed = mv.promotion.unwrap_or(moved);
            rem[nr] = (us, moved, mv.from);
            nr += 1;
            add[na] = (us, placed, mv.to);
            na += 1;
        }

        for perspective in [Color::White, Color::Black] {
            let p = perspective as usize;
            let r0 = Network::feature_index(perspective, rem[0].0 == perspective, rem[0].1, rem[0].2);
            let a0 = Network::feature_index(perspective, add[0].0 == perspective, add[0].1, add[0].2);
            let r1 = if nr > 1 {
                Network::feature_index(perspective, rem[1].0 == perspective, rem[1].1, rem[1].2)
            } else {
                0
            };
            let a1 = if na > 1 {
                Network::feature_index(perspective, add[1].0 == perspective, add[1].1, add[1].2)
            } else {
                0
            };
            let src = &prev[p].vals;
            let dst = &mut acc_next[p].vals;
            let wr0 = &weights[r0].vals;
            let wa0 = &weights[a0].vals;
            match (nr, na) {
                (1, 1) => {
                    for i in 0..HIDDEN_SIZE_HUGE {
                        dst[i] = src[i].wrapping_sub(wr0[i]).wrapping_add(wa0[i]);
                    }
                }
                (2, 1) => {
                    let wr1 = &weights[r1].vals;
                    for i in 0..HIDDEN_SIZE_HUGE {
                        dst[i] = src[i]
                            .wrapping_sub(wr0[i])
                            .wrapping_sub(wr1[i])
                            .wrapping_add(wa0[i]);
                    }
                }
                (1, 2) => {
                    let wa1 = &weights[a1].vals;
                    for i in 0..HIDDEN_SIZE_HUGE {
                        dst[i] = src[i]
                            .wrapping_sub(wr0[i])
                            .wrapping_add(wa0[i])
                            .wrapping_add(wa1[i]);
                    }
                }
                (2, 2) => {
                    let wr1 = &weights[r1].vals;
                    let wa1 = &weights[a1].vals;
                    for i in 0..HIDDEN_SIZE_HUGE {
                        dst[i] = src[i]
                            .wrapping_sub(wr0[i])
                            .wrapping_sub(wr1[i])
                            .wrapping_add(wa0[i])
                            .wrapping_add(wa1[i]);
                    }
                }
                _ => unreachable!("unexpected feature change count"),
            }
        }
    }

    /// Applies the difference between parent and child threat relations to the
    /// accumulators at `ply + 1` (piece-square features already updated).
    /// When the side to move moved its king, that perspective's threat
    /// orientation changed, so its whole accumulator is rebuilt from `rel_next`.
    fn apply_threat_diff(
        net: &Network,
        rel_prev: &[u32],
        rel_next: &[u32],
        us: Color,
        king_moved: bool,
        child: &Board,
        acc_next: &mut [Accumulator; 2],
    ) {
        let compact = net.compact_threats();
        let dim = if compact { threats::COMPACT_DIMENSIONS } else { threats::DIMENSIONS };
        for perspective in [Color::White, Color::Black] {
            let p = perspective as usize;
            if king_moved && perspective == us {
                net.refresh_perspective_with_rels(child, perspective, rel_next, &mut acc_next[p]);
                continue;
            }
            let king = child.king(perspective);
            let (mut i, mut j) = (0usize, 0usize);
            while i < rel_prev.len() || j < rel_next.len() {
                let ord = match (rel_prev.get(i), rel_next.get(j)) {
                    (Some(a), Some(b)) => a.cmp(b),
                    (Some(_), None) => std::cmp::Ordering::Less,
                    (None, Some(_)) => std::cmp::Ordering::Greater,
                    (None, None) => break,
                };
                match ord {
                    std::cmp::Ordering::Less => {
                        let idx = if compact {
                            threats::index_compact_for_perspective(rel_prev[i], perspective, king)
                        } else {
                            threats::index_for_perspective(rel_prev[i], perspective, king)
                        };
                        if idx < dim {
                            acc_next[p].remove_feature(threats::OFFSET + idx, net);
                        }
                        i += 1;
                    }
                    std::cmp::Ordering::Greater => {
                        let idx = if compact {
                            threats::index_compact_for_perspective(rel_next[j], perspective, king)
                        } else {
                            threats::index_for_perspective(rel_next[j], perspective, king)
                        };
                        if idx < dim {
                            acc_next[p].add_feature(threats::OFFSET + idx, net);
                        }
                        j += 1;
                    }
                    std::cmp::Ordering::Equal => {
                        i += 1;
                        j += 1;
                    }
                }
            }
        }
    }

    /// 256-wide variant of [`Self::apply_threat_diff`].
    fn apply_threat_diff_large(
        net: &Network,
        rel_prev: &[u32],
        rel_next: &[u32],
        us: Color,
        king_moved: bool,
        child: &Board,
        acc_next: &mut [AccumulatorLarge; 2],
    ) {
        let weights = net.feature_weights_large();
        for perspective in [Color::White, Color::Black] {
            let p = perspective as usize;
            if king_moved && perspective == us {
                net.refresh_perspective_large_with_rels(
                    child,
                    perspective,
                    rel_next,
                    &mut acc_next[p],
                );
                continue;
            }
            let king = child.king(perspective);
            let (mut i, mut j) = (0usize, 0usize);
            while i < rel_prev.len() || j < rel_next.len() {
                let ord = match (rel_prev.get(i), rel_next.get(j)) {
                    (Some(a), Some(b)) => a.cmp(b),
                    (Some(_), None) => std::cmp::Ordering::Less,
                    (None, Some(_)) => std::cmp::Ordering::Greater,
                    (None, None) => break,
                };
                match ord {
                    std::cmp::Ordering::Less => {
                        let idx = threats::index_for_perspective(rel_prev[i], perspective, king);
                        if idx < threats::DIMENSIONS {
                            acc_next[p].remove_row(&weights[threats::OFFSET + idx].vals);
                        }
                        i += 1;
                    }
                    std::cmp::Ordering::Greater => {
                        let idx = threats::index_for_perspective(rel_next[j], perspective, king);
                        if idx < threats::DIMENSIONS {
                            acc_next[p].add_row(&weights[threats::OFFSET + idx].vals);
                        }
                        j += 1;
                    }
                    std::cmp::Ordering::Equal => {
                        i += 1;
                        j += 1;
                    }
                }
            }
        }
    }

    #[inline]
    fn make_move(&mut self, ply: usize, mv: Move, meta: u8) {
        let us = self.board.side_to_move();
        let is_castle =
            meta_moved(meta) == Piece::King && self.board.colors(us).has(mv.to);
        {
            let Self {
                board,
                board_stack,
                acc_stack,
                acc_stack_large,
                acc_stack_huge,
                key_stack,
                net,
                tt,
                move_stack,
                ..
            } = self;
            // Read the parent position straight from `board` (still hot in
            // registers/L1) before copying it to the unmake stack; reading it
            // back from the fresh stack copy caused a wide store-forwarding
            // stall on every node.
            board_stack[ply] = board.clone();
            board.play_unchecked_known(mv, meta_moved(meta), meta_victim(meta), is_castle);
            let key = board.hash();
            key_stack[ply + 1] = key;
            move_stack[ply + 1] = mv;
            // Start the child's TT fetch now: the accumulator update below
            // provides latency cover before the child calls `probe`.
            tt.prefetch(key);
            if let Some(net_huge) = net.as_deref().filter(|n| n.is_huge()) {
                let (before_h, rest_h) = acc_stack_huge.split_at_mut(ply + 1);
                Self::update_accumulators_huge(
                    net_huge.feature_weights_huge(),
                    us,
                    is_castle,
                    &before_h[ply],
                    &mut rest_h[0],
                    mv,
                    meta,
                );
            } else if let Some(net_large) = net.as_deref().filter(|n| n.is_large()) {
                let (before_l, rest_l) = acc_stack_large.split_at_mut(ply + 1);
                Self::update_accumulators_large(
                    net_large.feature_weights_large(),
                    us,
                    is_castle,
                    &before_l[ply],
                    &mut rest_l[0],
                    mv,
                    meta,
                );
                if net_large.has_threats() {
                    let parent_view = threats::BoardView::from_board(&board_stack[ply]);
                    let child_view = threats::BoardView::from_board(board);
                    let mut rel_prev = [0u32; threats::MAX_ACTIVE];
                    let mut rel_next = [0u32; threats::MAX_ACTIVE];
                    let n_prev = threats::relations_into(&parent_view, &mut rel_prev);
                    let n_next = threats::relations_into(&child_view, &mut rel_next);
                    Self::apply_threat_diff_large(
                        net_large,
                        &rel_prev[..n_prev],
                        &rel_next[..n_next],
                        us,
                        meta_moved(meta) == Piece::King,
                        board,
                        &mut rest_l[0],
                    );
                }
            } else {
                let (before, rest) = acc_stack.split_at_mut(ply + 1);
                Self::update_accumulators(
                    net.as_deref(),
                    board,
                    us,
                    is_castle,
                    &before[ply],
                    &mut rest[0],
                    mv,
                    meta,
                );
                if let Some(net_t) = net.as_deref().filter(|n| n.has_threats()) {
                    let parent_view = threats::BoardView::from_board(&board_stack[ply]);
                    let child_view = threats::BoardView::from_board(board);
                    let mut rel_prev = [0u32; threats::MAX_ACTIVE];
                    let mut rel_next = [0u32; threats::MAX_ACTIVE];
                    let n_prev = threats::relations_into(&parent_view, &mut rel_prev);
                    let n_next = threats::relations_into(&child_view, &mut rel_next);
                    Self::apply_threat_diff(
                        net_t,
                        &rel_prev[..n_prev],
                        &rel_next[..n_next],
                        us,
                        meta_moved(meta) == Piece::King,
                        board,
                        &mut rest[0],
                    );
                }
            }
        }
    }

    #[inline]
    fn unmake_move(&mut self, ply: usize) {
        self.board = self.board_stack[ply].clone();
    }

    #[inline]
    fn has_non_pawn_material(&self, color: Color) -> bool {
        let minor_or_major = self.board.pieces(Piece::Knight)
            | self.board.pieces(Piece::Bishop)
            | self.board.pieces(Piece::Rook)
            | self.board.pieces(Piece::Queen);
        !(self.board.colors(color) & minor_or_major).is_empty()
    }

    fn negamax(
        &mut self,
        mut depth: i32,
        mut alpha: i32,
        beta: i32,
        ply: usize,
        allow_null: bool,
    ) -> i32 {
        self.nodes += 1;
        if self.check_stop() {
            return 0;
        }
        if ply > self.seldepth as usize {
            self.seldepth = ply as u8;
        }
        if ply >= MAX_PLY - 1 {
            return self.evaluate(ply);
        }
        let halfmove_clock = self.board.halfmove_clock() as usize;
        if halfmove_clock >= 100
            || (halfmove_clock >= 4 && self.is_repetition(ply, halfmove_clock))
            || self.insufficient_material()
        {
            return 0;
        }

        if let Some(score) = self.probe_tablebase(ply) {
            return score;
        }

        let key = self.key_stack[ply];
        let probe = self.tt.probe(key, ply);
        let tt_move = probe.and_then(|p| unpack_move(p.mv));
        let in_check = !self.board.checkers().is_empty();
        let is_pv = beta - alpha > 1;

        if depth <= 0 {
            return self.qsearch(alpha, beta, ply, tt_move);
        }

        // Check extension: search a full ply deeper when in check.
        if in_check {
            depth = (depth + 1).min(MAX_PLY as i32 - 2);
        }

        if let Some(probe) = probe {
            if probe.depth >= depth {
                match probe.bound {
                    BOUND_EXACT => return probe.score,
                    BOUND_LOWER if probe.score >= beta => return probe.score,
                    BOUND_UPPER if probe.score <= alpha => return probe.score,
                    _ => {}
                }
            }
        }

        // Static eval, reused by reverse futility and quiet-move futility pruning.
        let static_eval = if !in_check && depth <= 5 { self.evaluate(ply) } else { -INF };

        // Reverse futility pruning (static null move): if a shallow search is
        // already well above beta, trust the static eval instead of searching.
        if !in_check && depth <= tune().rfp_max_depth && beta.abs() < MATE_THRESHOLD {
            if static_eval - tune().rfp_margin * depth >= beta {
                return static_eval;
            }
        }

        // Null move pruning: give the opponent a free move in non-check nodes;
        // if we still beat beta the position is likely a cutoff.
        if allow_null
            && !in_check
            && depth >= tune().nmp_min_depth
            && beta.abs() < MATE_THRESHOLD
            && self.board.halfmove_clock() < 90
            && self.has_non_pawn_material(self.board.side_to_move())
        {
            if let Some(null_board) = self.board.null_move() {
                self.board_stack[ply] = self.board.clone();
                self.acc_stack[ply + 1] = self.acc_stack[ply];
                self.acc_stack_large[ply + 1] = self.acc_stack_large[ply];
                self.acc_stack_huge[ply + 1] = self.acc_stack_huge[ply];
                self.board = null_board;
                let null_key = self.board.hash();
                self.key_stack[ply + 1] = null_key;
                self.tt.prefetch(null_key);
                let r = tune().nmp_base + depth / tune().nmp_div;
                let score = -self.negamax(depth - 1 - r, -beta, -beta + 1, ply + 1, false);
                self.unmake_move(ply);
                if self.aborted {
                    return 0;
                }
                if score >= beta {
                    return if score > MATE_THRESHOLD { beta } else { score };
                }
            }
        }

        let mut count = 0usize;
        {
            let board = &self.board;
            let their_occ = board.colors(!board.side_to_move());
            let moves = &mut self.move_buf[ply];
            let metas = &mut self.meta_buf[ply];
            board.generate_moves(|pm| {
                let piece = pm.piece;
                for mv in pm {
                    if count < MAX_MOVES {
                        let victim = victim_piece(board, mv.to, their_occ);
                        let tactical = victim.is_some()
                            || mv.promotion.is_some()
                            || (piece == Piece::Pawn && mv.from.file() != mv.to.file());
                        moves[count] = mv;
                        metas[count] = pack_meta(piece, victim, !tactical);
                        count += 1;
                    }
                }
                false
            });
        }
        if count == 0 {
            return if self.board.checkers().is_empty() { 0 } else { -MATE_SCORE + ply as i32 };
        }

        let stm = self.board.side_to_move() as usize;
        let prev_mv = self.move_stack[ply];
        let counter = if prev_mv == NULL_MOVE {
            NULL_MOVE
        } else {
            self.countermove[prev_mv.from as usize][prev_mv.to as usize]
        };
        for i in 0..count {
            let mv = self.move_buf[ply][i];
            let meta = self.meta_buf[ply][i];
            let score = score_move_meta(
                stm,
                mv,
                meta,
                tt_move,
                &self.killers[ply],
                counter,
                &self.history,
                self.policy.as_deref(),
            );
            self.score_buf[ply][i] = score;
        }

        let alpha_orig = alpha;
        let mut best_score = -INF;
        let mut best_move = NULL_MOVE;
        let mut moves_tried = 0usize;

        for i in 0..count {
            // Selection sort: bring the highest-scoring remaining move forward.
            // The running best stays in a register so each comparison is a
            // single load.
            let mut best_i = i;
            let mut best = self.score_buf[ply][i];
            for j in (i + 1)..count {
                let s = self.score_buf[ply][j];
                if s > best {
                    best = s;
                    best_i = j;
                }
            }
            if best_i != i {
                self.move_buf[ply].swap(i, best_i);
                self.meta_buf[ply].swap(i, best_i);
                let old = std::mem::replace(&mut self.score_buf[ply][i], best);
                self.score_buf[ply][best_i] = old;
            }

            let mv = self.move_buf[ply][i];
            let meta = self.meta_buf[ply][i];
            let quiet = meta & META_QUIET != 0;
            let is_tt = Some(mv) == tt_move;
            let is_killer = mv == self.killers[ply][0] || mv == self.killers[ply][1];

            // Shallow-depth pruning of quiet moves that cannot raise alpha.
            if quiet && !in_check && best_score > -MATE_THRESHOLD {
                // Futility pruning.
                if depth <= tune().fut_max_depth
                    && static_eval + tune().fut_margin * depth + tune().fut_base <= alpha
                {
                    continue;
                }
                // Late move pruning (non-PV nodes only).
                if depth <= 3 && !is_pv && moves_tried >= lmp_threshold(depth) {
                    continue;
                }
            }

            // Late move reductions: search late quiet moves shallower and
            // re-search at full depth if they beat alpha.
            let reduction = if depth >= 3
                && moves_tried >= 2
                && quiet
                && !in_check
                && !is_tt
                && !is_killer
            {
                lmr(depth, moves_tried, is_pv)
            } else {
                0
            };

            self.make_move(ply, mv, meta);
            let mut score;
            if moves_tried == 0 {
                // The first move of a node always gets the full window.
                score = -self.negamax(depth - 1, -beta, -alpha, ply + 1, true);
            } else {
                // Principal variation search: scout with a null window, then
                // re-search in full when the move beats alpha.
                score = -self.negamax(depth - 1 - reduction, -alpha - 1, -alpha, ply + 1, true);
                if reduction > 0 && score > alpha && !self.aborted {
                    score = -self.negamax(depth - 1, -alpha - 1, -alpha, ply + 1, true);
                }
                if score > alpha && score < beta && !self.aborted {
                    score = -self.negamax(depth - 1, -beta, -alpha, ply + 1, true);
                }
            }
            self.unmake_move(ply);
            if self.aborted {
                return 0;
            }
            moves_tried += 1;

            if score > best_score {
                best_score = score;
                best_move = mv;
            }
            if score > alpha {
                alpha = score;
                if alpha >= beta {
                    if quiet {
                        if self.killers[ply][0] != mv {
                            self.killers[ply][1] = self.killers[ply][0];
                            self.killers[ply][0] = mv;
                        }
                        if prev_mv != NULL_MOVE {
                            self.countermove[prev_mv.from as usize][prev_mv.to as usize] = mv;
                        }
                        let bonus = depth * depth;
                        let h = &mut self.history[stm][mv.from as usize][mv.to as usize];
                        *h = (*h + bonus).min(800_000);
                    }
                    break;
                }
            }
        }

        let bound = if best_score >= beta {
            BOUND_LOWER
        } else if best_score <= alpha_orig {
            BOUND_UPPER
        } else {
            BOUND_EXACT
        };
        let mv_bits = if best_move == NULL_MOVE { 0 } else { pack_move(best_move) };
        self.tt.store(key, mv_bits, best_score, depth, bound, ply);
        best_score
    }

    fn qsearch(&mut self, mut alpha: i32, beta: i32, ply: usize, tt_move: Option<Move>) -> i32 {
        self.nodes += 1;
        if self.check_stop() {
            return 0;
        }
        if ply > self.seldepth as usize {
            self.seldepth = ply as u8;
        }
        if ply >= MAX_PLY - 1 {
            return self.evaluate(ply);
        }
        let halfmove_clock = self.board.halfmove_clock() as usize;
        if halfmove_clock >= 100
            || (halfmove_clock >= 4 && self.is_repetition(ply, halfmove_clock))
            || self.insufficient_material()
        {
            return 0;
        }

        if let Some(score) = self.probe_tablebase(ply) {
            return score;
        }

        let in_check = !self.board.checkers().is_empty();
        let mut best_score;
        let stand_pat;
        if !in_check {
            let sp = self.evaluate(ply);
            stand_pat = sp;
            if sp >= beta {
                return sp;
            }
            if sp > alpha {
                alpha = sp;
            }
            best_score = sp;
        } else {
            stand_pat = -INF;
            best_score = -INF;
        }

        let count;
        {
            let board = &self.board;
            let their_occ = board.colors(!board.side_to_move());
            let moves = &mut self.move_buf[ply];
            let metas = &mut self.meta_buf[ply];
            if in_check {
                let mut n = 0usize;
                board.generate_moves(|pm| {
                    let piece = pm.piece;
                    for mv in pm {
                        if n < MAX_MOVES {
                            let is_capture = their_occ.has(mv.to);
                            let victim = if is_capture {
                                victim_piece_occupied(board, mv.to)
                            } else {
                                None
                            };
                            moves[n] = mv;
                            metas[n] = pack_meta(piece, victim, false);
                            n += 1;
                        }
                    }
                    false
                });
                count = n;
            } else {
                count = generate_tactical_moves(board, their_occ, moves, metas);
            }
        }

        // Tactical-only filtering happened during move generation above so
        // quiet moves never pay for victim lookup / metadata packing.
        let kept = count;
        if kept == 0 {
            if in_check {
                return -MATE_SCORE + ply as i32;
            }
            return best_score;
        }
        let stm = self.board.side_to_move() as usize;
        let prev_mv = self.move_stack[ply];
        let counter = if prev_mv == NULL_MOVE {
            NULL_MOVE
        } else {
            self.countermove[prev_mv.from as usize][prev_mv.to as usize]
        };
        for i in 0..kept {
            let mv = self.move_buf[ply][i];
            let meta = self.meta_buf[ply][i];
            self.score_buf[ply][i] = score_move_meta(
                stm,
                mv,
                meta,
                tt_move,
                &self.killers[ply],
                counter,
                &self.history,
                self.policy.as_deref(),
            );
        }

        for i in 0..kept {
            let mut best_i = i;
            let mut best = self.score_buf[ply][i];
            for j in (i + 1)..kept {
                let s = self.score_buf[ply][j];
                if s > best {
                    best = s;
                    best_i = j;
                }
            }
            if best_i != i {
                self.move_buf[ply].swap(i, best_i);
                self.meta_buf[ply].swap(i, best_i);
                let old = std::mem::replace(&mut self.score_buf[ply][i], best);
                self.score_buf[ply][best_i] = old;
            }

            let mv = self.move_buf[ply][i];
            let meta = self.meta_buf[ply][i];
            if !in_check && mv.promotion.is_none() {
                let victim = meta_victim(meta);
                let moved = meta_moved(meta);
                let is_ep =
                    moved == Piece::Pawn && mv.from.file() != mv.to.file() && victim.is_none();
                let gain = match victim {
                    Some(p) => SEE_VALUES[p as usize],
                    None if is_ep => SEE_VALUES[Piece::Pawn as usize],
                    None => 0,
                };
                if gain > 0 {
                    // Delta pruning: even winning the captured piece cannot
                    // reach alpha.
                    if stand_pat + gain + tune().delta_margin <= alpha {
                        continue;
                    }
                    // Static exchange evaluation: skip captures that lose material.
                    if see(&self.board, mv) < 0 {
                        continue;
                    }
                }
            }
            self.make_move(ply, mv, meta);
            let score = -self.qsearch(-beta, -alpha, ply + 1, None);
            self.unmake_move(ply);
            if self.aborted {
                return 0;
            }
            if score > best_score {
                best_score = score;
                if score > alpha {
                    alpha = score;
                    if alpha >= beta {
                        break;
                    }
                }
            }
        }
        best_score
    }
}

#[inline]
fn format_score(score: i32) -> String {
    if score > MATE_THRESHOLD {
        let plies = MATE_SCORE - score;
        format!("mate {}", (plies + 1) / 2)
    } else if score < -MATE_THRESHOLD {
        let plies = MATE_SCORE + score;
        format!("mate -{}", (plies + 1) / 2)
    } else {
        format!("cp {score}")
    }
}

const META_QUIET: u8 = 0x80;

#[inline(always)]
fn pack_meta(moved: Piece, victim: Option<Piece>, quiet: bool) -> u8 {
    let victim_bits = victim.map_or(0, |p| p as u8 + 1);
    (moved as u8) | (victim_bits << 3) | if quiet { META_QUIET } else { 0 }
}

/// Decode tables for the 3-bit fields packed by [`pack_meta`]. A table load
/// replaces the branchy match on every hot-path decode.
const MOVED_LUT: [Piece; 8] = [
    Piece::Pawn,
    Piece::Knight,
    Piece::Bishop,
    Piece::Rook,
    Piece::Queen,
    Piece::King,
    Piece::Pawn,
    Piece::Pawn,
];

const VICTIM_LUT: [Option<Piece>; 8] = [
    None,
    Some(Piece::Pawn),
    Some(Piece::Knight),
    Some(Piece::Bishop),
    Some(Piece::Rook),
    Some(Piece::Queen),
    Some(Piece::King),
    None,
];

#[inline(always)]
fn meta_moved(meta: u8) -> Piece {
    MOVED_LUT[(meta & 7) as usize]
}

#[inline(always)]
fn meta_victim(meta: u8) -> Option<Piece> {
    VICTIM_LUT[((meta >> 3) & 7) as usize]
}

/// Appends tactical pawn moves (`mv` in `PieceMoves`) with the metadata
/// expected by quiescence search.
#[inline(always)]
fn push_tactical_moves(
    board: &Board,
    their_occ: BitBoard,
    piece: Piece,
    from: Square,
    to: BitBoard,
    moves: &mut [Move; MAX_MOVES],
    metas: &mut [u8; MAX_MOVES],
    count: &mut usize,
) {
    for mv in (PieceMoves { piece, from, to }) {
        if *count < MAX_MOVES {
            let victim = if their_occ.has(mv.to) {
                victim_piece_occupied(board, mv.to)
            } else {
                None
            };
            moves[*count] = mv;
            metas[*count] = pack_meta(piece, victim, false);
            *count += 1;
        }
    }
}

/// Generates legal captures, en-passant captures and promotions for a
/// position not in check, in the same order as `Board::generate_moves`
/// filtered to those moves. Quiescence search never searches quiet moves in
/// this case, so skipping their generation saves most of the movegen work.
#[inline]
fn generate_tactical_moves(
    board: &Board,
    their_occ: BitBoard,
    moves: &mut [Move; MAX_MOVES],
    metas: &mut [u8; MAX_MOVES],
) -> usize {
    let color = board.side_to_move();
    let their_pieces = board.colors(!color);
    let our_king = board.king(color);
    let pinned = board.pinned();
    let blockers = board.occupied();
    let pinned_ray_moves = |piece: Square| get_line_rays(our_king, piece);
    let mut count = 0usize;

    // Pawns: non-pinned then pinned, then en passant last.
    let pawns = board.colored_pieces(color, Piece::Pawn);
    let promo_mask = Rank::Eighth.relative_to(color).bitboard();
    for piece in pawns & !pinned {
        let to = (get_pawn_attacks(piece, color) & their_pieces)
            | (get_pawn_quiets(piece, color, blockers) & promo_mask);
        if !to.is_empty() {
            push_tactical_moves(
                board, their_occ, Piece::Pawn, piece, to, moves, metas, &mut count,
            );
        }
    }
    for piece in pawns & pinned {
        let to = ((get_pawn_attacks(piece, color) & their_pieces)
            | (get_pawn_quiets(piece, color, blockers) & promo_mask))
            & pinned_ray_moves(piece);
        if !to.is_empty() {
            push_tactical_moves(
                board, their_occ, Piece::Pawn, piece, to, moves, metas, &mut count,
            );
        }
    }
    if let Some(en_passant) = board.en_passant() {
        let their_diagonal_sliders = their_pieces
            & (board.pieces(Piece::Bishop) | board.pieces(Piece::Queen));
        let their_orthogonal_sliders = their_pieces
            & (board.pieces(Piece::Rook) | board.pieces(Piece::Queen));
        let dest = Square::new(en_passant, Rank::Third.relative_to(!color));
        let victim = Square::new(en_passant, Rank::Fourth.relative_to(!color));
        for piece in get_pawn_attacks(dest, !color) & pawns {
            let b = blockers ^ victim.bitboard() ^ piece.bitboard() | dest.bitboard();
            if !(get_bishop_rays(our_king) & their_diagonal_sliders).is_empty()
                && !(get_bishop_moves(our_king, b) & their_diagonal_sliders).is_empty()
            {
                continue;
            }
            if !(get_rook_rays(our_king) & their_orthogonal_sliders).is_empty()
                && !(get_rook_moves(our_king, b) & their_orthogonal_sliders).is_empty()
            {
                continue;
            }
            if count < MAX_MOVES {
                moves[count] = Move { from: piece, to: dest, promotion: None };
                metas[count] = pack_meta(Piece::Pawn, None, false);
                count += 1;
            }
        }
    }

    // Knights: pinned knights cannot move without leaving the king in check.
    for piece in board.colored_pieces(color, Piece::Knight) & !pinned {
        let to = get_knight_moves(piece) & their_pieces;
        if !to.is_empty() {
            push_tactical_moves(
                board, their_occ, Piece::Knight, piece, to, moves, metas, &mut count,
            );
        }
    }

    // Sliding pieces: bishops, rooks, queens.
    macro_rules! add_sliders {
        ($piece_type:expr, $attacks:expr) => {{
            let pieces = board.colored_pieces(color, $piece_type);
            for piece in pieces & !pinned {
                let to = $attacks(piece, blockers) & their_pieces;
                if !to.is_empty() {
                    push_tactical_moves(
                        board, their_occ, $piece_type, piece, to, moves, metas, &mut count,
                    );
                }
            }
            for piece in pieces & pinned {
                let to = $attacks(piece, blockers) & their_pieces & pinned_ray_moves(piece);
                if !to.is_empty() {
                    push_tactical_moves(
                        board, their_occ, $piece_type, piece, to, moves, metas, &mut count,
                    );
                }
            }
        }};
    }
    add_sliders!(Piece::Bishop, get_bishop_moves);
    add_sliders!(Piece::Rook, get_rook_moves);
    add_sliders!(Piece::Queen, |sq, b| {
        get_bishop_moves(sq, b) | get_rook_moves(sq, b)
    });

    // King: only safe captures are tactical. Castling is always quiet and is
    // never searched by quiescence; check evasions take the full-generator path.
    let their_bishops_queens = their_pieces & (board.pieces(Piece::Bishop) | board.pieces(Piece::Queen));
    let their_rooks_queens = their_pieces & (board.pieces(Piece::Rook) | board.pieces(Piece::Queen));
    let their_knights = their_pieces & board.pieces(Piece::Knight);
    let their_king = their_pieces & board.pieces(Piece::King);
    let their_pawns = their_pieces & board.pieces(Piece::Pawn);
    let mut king_to = BitBoard::EMPTY;
    for to in get_king_moves(our_king) & their_pieces {
        let b = blockers ^ our_king.bitboard() | to.bitboard();
        if !(get_bishop_moves(to, b) & their_bishops_queens).is_empty()
            || !(get_rook_moves(to, b) & their_rooks_queens).is_empty()
            || !(get_knight_moves(to) & their_knights).is_empty()
            || !(get_king_moves(to) & their_king).is_empty()
            || !(get_pawn_attacks(to, color) & their_pawns).is_empty()
        {
            continue;
        }
        king_to |= to.bitboard();
    }
    if !king_to.is_empty() {
        push_tactical_moves(
            board, their_occ, Piece::King, our_king, king_to, moves, metas, &mut count,
        );
    }

    count
}

/// Identifies the piece on an occupied square without the linear
/// `Piece::ALL` scan of `Board::piece_on`.
#[inline(always)]
fn victim_piece_occupied(board: &Board, to: Square) -> Option<Piece> {
    if board.pieces(Piece::Pawn).has(to) {
        Some(Piece::Pawn)
    } else if board.pieces(Piece::Knight).has(to) {
        Some(Piece::Knight)
    } else if board.pieces(Piece::Bishop).has(to) {
        Some(Piece::Bishop)
    } else if board.pieces(Piece::Rook).has(to) {
        Some(Piece::Rook)
    } else if board.pieces(Piece::Queen).has(to) {
        Some(Piece::Queen)
    } else {
        debug_assert!(board.pieces(Piece::King).has(to));
        Some(Piece::King)
    }
}

/// Returns the captured piece on `to`, skipping the half-dozen bitboard
/// probes of `Board::piece_on` for the common quiet-move case. The caller
/// already knows the opponent's occupancy mask.
#[inline(always)]
fn victim_piece(board: &Board, to: Square, their_occ: BitBoard) -> Option<Piece> {
    if !their_occ.has(to) {
        return None;
    }
    victim_piece_occupied(board, to)
}

#[inline(always)]
fn score_move_meta(
    stm: usize,
    mv: Move,
    meta: u8,
    tt_move: Option<Move>,
    killers: &[Move; 2],
    countermove: Move,
    history: &[[[i32; 64]; 64]; 2],
    policy: Option<&Policy>,
) -> i32 {
    if Some(mv) == tt_move {
        return 2_000_000;
    }
    // Quiet moves dominate the move list: skip victim/promotion decoding
    // entirely for them. History scores are maintained within
    // [0, 800_000] by the cutoff update, so no clamp is needed.
    if meta & META_QUIET != 0 {
        if mv == killers[0] {
            return 900_000;
        }
        if mv == killers[1] {
            return 890_000;
        }
        if mv == countermove {
            return 880_000;
        }
        let bonus = policy.map_or(0, |p| p.score(meta_moved(meta), mv.from, mv.to));
        return history[stm][mv.from as usize][mv.to as usize] + bonus;
    }
    let moved = meta_moved(meta);
    let victim = meta_victim(meta);
    let is_ep = moved == Piece::Pawn
        && mv.from.file() != mv.to.file()
        && victim.is_none();
    let victim_value = if is_ep {
        MATERIAL[Piece::Pawn as usize]
    } else {
        victim.map(|p| MATERIAL[p as usize]).unwrap_or(0)
    };
    let promo_value = mv.promotion.map(|p| MATERIAL[p as usize]).unwrap_or(0);

    if victim_value > 0 || mv.promotion.is_some() {
        let mut score = 1_000_000 + victim_value * 16 - MATERIAL[moved as usize] / 10 + promo_value * 8;
        if victim_value == 0 {
            score += 200_000;
        }
        return score;
    }
    if mv == killers[0] {
        return 900_000;
    }
    if mv == killers[1] {
        return 890_000;
    }
    if mv == countermove {
        return 880_000;
    }
    let bonus = policy.map_or(0, |p| p.score(meta_moved(meta), mv.from, mv.to));
    history[stm][mv.from as usize][mv.to as usize] + bonus
}

/// Tunable search parameters. Defaults match the hand-tuned values; each can
/// be overridden through an environment variable for SPRT/SPSA tuning
/// without recompiling.
#[derive(Clone, Copy, Debug)]
pub struct TuneParams {
    pub rfp_margin: i32,
    pub rfp_max_depth: i32,
    pub fut_margin: i32,
    pub fut_base: i32,
    pub fut_max_depth: i32,
    pub nmp_base: i32,
    pub nmp_div: i32,
    pub nmp_min_depth: i32,
    pub lmr_a: f64,
    pub lmr_b: f64,
    pub lmp1: usize,
    pub lmp2: usize,
    pub lmp3: usize,
    pub asp_delta: i32,
    pub delta_margin: i32,
}

impl Default for TuneParams {
    fn default() -> Self {
        Self {
            rfp_margin: 120,
            rfp_max_depth: 5,
            fut_margin: 120,
            fut_base: 60,
            fut_max_depth: 4,
            nmp_base: 2,
            nmp_div: 6,
            nmp_min_depth: 3,
            lmr_a: 0.75,
            lmr_b: 2.25,
            lmp1: 4,
            lmp2: 7,
            lmp3: 12,
            asp_delta: 30,
            delta_margin: 120,
        }
    }
}

fn env_param<T: std::str::FromStr>(name: &str, default: T) -> T {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default)
}

/// Parsed `SEARCH_*` environment overrides (read once per process).
#[inline]
pub fn tune() -> &'static TuneParams {
    static PARAMS: std::sync::OnceLock<TuneParams> = std::sync::OnceLock::new();
    PARAMS.get_or_init(|| {
        let d = TuneParams::default();
        TuneParams {
            rfp_margin: env_param("SEARCH_RFP_MARGIN", d.rfp_margin),
            rfp_max_depth: env_param("SEARCH_RFP_DEPTH", d.rfp_max_depth),
            fut_margin: env_param("SEARCH_FUT_MARGIN", d.fut_margin),
            fut_base: env_param("SEARCH_FUT_BASE", d.fut_base),
            fut_max_depth: env_param("SEARCH_FUT_DEPTH", d.fut_max_depth),
            nmp_base: env_param("SEARCH_NMP_BASE", d.nmp_base),
            nmp_div: env_param("SEARCH_NMP_DIV", d.nmp_div),
            nmp_min_depth: env_param("SEARCH_NMP_MIN_DEPTH", d.nmp_min_depth),
            lmr_a: env_param("SEARCH_LMR_A", d.lmr_a),
            lmr_b: env_param("SEARCH_LMR_B", d.lmr_b),
            lmp1: env_param("SEARCH_LMP1", d.lmp1),
            lmp2: env_param("SEARCH_LMP2", d.lmp2),
            lmp3: env_param("SEARCH_LMP3", d.lmp3),
            asp_delta: env_param("SEARCH_ASP_DELTA", d.asp_delta),
            delta_margin: env_param("SEARCH_DELTA_MARGIN", d.delta_margin),
        }
    })
}

/// Precomputed late-move-reduction table (avoids `ln` calls per candidate move).
fn lmr_table() -> &'static [[i8; 64]; 33] {
    static TABLE: std::sync::OnceLock<[[i8; 64]; 33]> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        let p = tune();
        let mut t = [[0i8; 64]; 33];
        for d in 1..33usize {
            for m in 1..64usize {
                let r = (p.lmr_a + ((d as f64).ln() * (m as f64).ln()) / p.lmr_b).round() as i8;
                t[d][m] = r;
            }
        }
        t
    })
}

/// Late move reduction as a function of remaining depth and move index.
/// PV nodes get one ply less reduction.
#[inline]
fn lmr(depth: i32, move_num: usize, is_pv: bool) -> i32 {
    let d = depth.clamp(1, 32) as usize;
    let m = move_num.clamp(1, 63);
    let mut r = i32::from(lmr_table()[d][m]);
    if is_pv {
        r -= 1;
    }
    r.clamp(0, depth - 1)
}

/// Number of moves searched before late-move pruning skips quiet moves at a
/// given shallow depth (non-PV nodes only).
#[inline]
fn lmp_threshold(depth: i32) -> usize {
    let p = tune();
    match depth {
        1 => p.lmp1,
        2 => p.lmp2,
        3 => p.lmp3,
        _ => usize::MAX,
    }
}

/// Piece values used by the static exchange evaluation.
const SEE_VALUES: [i32; 6] = [100, 320, 330, 500, 900, 100_000];

/// Returns the white and black attackers of `sq` with the given occupancy.
#[inline]
fn see_attackers(board: &Board, sq: Square, occ: BitBoard) -> (BitBoard, BitBoard) {
    let white = board.colors(Color::White) & occ;
    let black = board.colors(Color::Black) & occ;
    let pawns = board.pieces(Piece::Pawn);
    let knights = get_knight_moves(sq) & board.pieces(Piece::Knight);
    let diagonal = (board.pieces(Piece::Bishop) | board.pieces(Piece::Queen))
        & get_bishop_moves(sq, occ);
    let straight =
        (board.pieces(Piece::Rook) | board.pieces(Piece::Queen)) & get_rook_moves(sq, occ);
    let kings = get_king_moves(sq) & board.pieces(Piece::King);
    let white_attackers = (get_pawn_attacks(sq, Color::Black) & pawns & white)
        | ((knights | diagonal | straight | kings) & white);
    let black_attackers = (get_pawn_attacks(sq, Color::White) & pawns & black)
        | ((knights | diagonal | straight | kings) & black);
    (white_attackers, black_attackers)
}

/// Static exchange evaluation of a capture `mv`: the material gain of the
/// exchange sequence starting with `mv`, from the mover's point of view.
fn see(board: &Board, mv: Move) -> i32 {
    let from = mv.from;
    let to = mv.to;
    let us = board.side_to_move();
    let Some(moved) = board.piece_on(from) else {
        return 0;
    };
    if moved == Piece::King {
        return 0;
    }
    let mut occ = board.occupied() ^ from.bitboard();
    let mut gain = [0i32; 34];
    let victim = board.piece_on(to);
    let is_ep = moved == Piece::Pawn && from.file() != mv.to.file() && victim.is_none();
    let current_piece = mv.promotion.unwrap_or(moved);
    gain[0] = if let Some(v) = victim {
        occ ^= to.bitboard();
        SEE_VALUES[v as usize]
    } else if is_ep {
        let cap_sq = Square::new(to.file(), from.rank());
        occ ^= cap_sq.bitboard();
        SEE_VALUES[Piece::Pawn as usize]
    } else {
        0
    };
    if gain[0] == 0 {
        return 0;
    }
    // Value of the piece currently sitting on `to` (what the next capturer wins).
    let mut on_to = SEE_VALUES[current_piece as usize];
    let mut side = !us;
    let mut d = 0usize;
    loop {
        let (w_att, b_att) = see_attackers(board, to, occ);
        let attackers = if side == Color::White { w_att } else { b_att };
        if attackers.is_empty() {
            break;
        }
        // Least valuable attacker.
        let mut chosen = None;
        for piece in [
            Piece::Pawn,
            Piece::Knight,
            Piece::Bishop,
            Piece::Rook,
            Piece::Queen,
            Piece::King,
        ] {
            let bb = attackers & board.colored_pieces(side, piece);
            if !bb.is_empty() {
                chosen = Some((bb.into_iter().next().unwrap(), piece));
                break;
            }
        }
        let Some((sq, piece)) = chosen else { break };
        if piece == Piece::King {
            // A king cannot recapture on a defended square.
            let occ_after = occ ^ sq.bitboard();
            let (w2, b2) = see_attackers(board, to, occ_after);
            let opp_attackers = if side == Color::White { b2 } else { w2 };
            if !opp_attackers.is_empty() {
                break;
            }
        }
        d += 1;
        if d >= 32 {
            break;
        }
        gain[d] = -gain[d - 1] + on_to;
        on_to = SEE_VALUES[piece as usize];
        occ ^= sq.bitboard();
        side = !side;
    }
    while d > 0 {
        gain[d - 1] = gain[d - 1].min(-gain[d]);
        d -= 1;
    }
    gain[0]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn see_basic_exchanges() {
        let case = |fen: &str, uci: &str| -> i32 {
            let board: Board = fen.parse().unwrap();
            let mv = cozy_chess::util::parse_uci_move(&board, uci).unwrap();
            see(&board, mv)
        };
        // Undefended pawn capture by a rook.
        assert_eq!(case("k7/8/8/3p4/4R3/8/8/4K3 w - - 0 1", "e4d5"), 100);
        // Rook takes a pawn defended by a pawn: loses the exchange.
        assert_eq!(case("k7/8/2p5/3p4/4R3/8/8/4K3 w - - 0 1", "e4d5"), -400);
        // Pawn takes a knight defended by a pawn: wins a minor.
        assert_eq!(case("k7/8/2p5/3n4/2P5/8/8/4K3 w - - 0 1", "c4d5"), 220);
        // Queen takes a pawn defended by a pawn: loses the queen for a pawn.
        assert_eq!(case("k7/8/2p5/3p4/8/8/8/3QK3 w - - 0 1", "d1d5"), -800);
    }

    #[test]
    fn move_pack_roundtrip() {
        let mvs = ["e2e4", "e7e5", "e1g1", "a7a8q", "b7b8n", "g1f3"];
        let mut board = Board::startpos();
        for uci in &mvs[..1] {
            let mv = cozy_chess::util::parse_uci_move(&board, uci).unwrap();
            assert_eq!(unpack_move(pack_move(mv)), Some(mv));
            board.play(mv);
        }
        let mv = "e7e5".parse::<Move>().unwrap();
        assert_eq!(unpack_move(pack_move(mv)), Some(mv));
        let promo = Move {
            from: Square::A7,
            to: Square::A8,
            promotion: Some(Piece::Queen),
        };
        assert_eq!(unpack_move(pack_move(promo)), Some(promo));
        assert_eq!(unpack_move(0), None);
    }

    #[test]
    fn search_accumulators_match_reference() {
        use crate::nnue::{reference_eval, tests::synthetic_network};

        let net = Arc::new(synthetic_network(12345));
        let mut s = Searcher::new(4);
        s.set_network(Some(Arc::clone(&net)));

        // Exercises castling, captures, en passant, and promotion lines.
        let lines: [(&str, &[&str]); 4] = [
            (
                "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
                &["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8c5", "e1g1", "g8f6", "d2d3", "d7d6", "c1g5", "c8g4", "h2h3", "e8g8"],
            ),
            (
                "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
                &["e5f6"],
            ),
            ("8/P6k/8/8/8/8/8/K7 w - - 0 1", &["a7a8q"]),
            ("1r5k/P7/8/8/8/8/8/K7 w - - 0 1", &["a7b8n"]),
        ];

        for (fen, line) in lines {
            s.board = fen.parse().unwrap();
            s.acc_stack[0] = [Accumulator::default(); 2];
            net.init_accumulators(&s.board, &mut s.acc_stack[0]);
            for uci in line {
                let mv = cozy_chess::util::parse_uci_move(&s.board, uci).unwrap();
                let parent = s.board.clone();
                let piece = parent.piece_on(mv.from).unwrap();
                let victim = victim_piece(&parent, mv.to, parent.colors(!parent.side_to_move()));
                let tactical = victim.is_some()
                    || mv.promotion.is_some()
                    || (piece == Piece::Pawn && mv.from.file() != mv.to.file());
                let meta = pack_meta(piece, victim, !tactical);
                let us = parent.side_to_move();
                let is_castle = piece == Piece::King && parent.colors(us).has(mv.to);
                let mut next = [Accumulator::default(); 2];
                let mut child_board = parent.clone();
                child_board.play_unchecked(mv);
                Searcher::update_accumulators(
                    s.net.as_deref(),
                    &child_board,
                    us,
                    is_castle,
                    &s.acc_stack[0],
                    &mut next,
                    mv,
                    meta,
                );
                s.acc_stack[1] = next;
                s.board = child_board;
                s.acc_stack[0] = s.acc_stack[1];
                let stm = s.board.side_to_move() as usize;
                let incremental = net.evaluate(&s.board, &s.acc_stack[0][stm], &s.acc_stack[0][1 - stm]);
                let reference = reference_eval(&net, &s.board);
                assert_eq!(incremental, reference, "after {uci} in {fen}");
            }
        }
    }

    #[test]
    fn search_eval_matches_reference_at_every_node() {
        use crate::nnue::tests::synthetic_network;

        let net = Arc::new(synthetic_network(777));
        let mut s = Searcher::new(4);
        s.set_network(Some(Arc::clone(&net)));
        s.verify_eval = true;

        let fens = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        ];
        for fen in fens {
            let board: Board = fen.parse().unwrap();
            let limits = SearchLimits {
                depth: Some(4),
                nodes: Some(3000),
                ..Default::default()
            };
            let res = s.search(&board, &[], &limits);
            assert!(res.best_move.is_some(), "no move for {fen}");
            s.clear_state();
        }
    }

    #[test]
    fn search_eval_matches_reference_with_input_buckets() {
        use crate::nnue::tests::synthetic_input_bucketed_network;

        let net = Arc::new(synthetic_input_bucketed_network(889));
        let mut s = Searcher::new(4);
        s.set_network(Some(Arc::clone(&net)));
        s.verify_eval = true;

        let fens = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "r1bq1rk1/pp2n1pp/4pp2/4n3/2Q5/PP2P1P1/1B3PBP/R3K1NR w KQ - 1 16",
            "2kr1b1r/ppp2pp1/2n4p/4pb2/2P4P/PPNnB1P1/5PBN/R4RK1 b - - 0 16",
            "r1b1k2r/1pp2ppp/1bn1p3/pBq3B1/P1NnQ3/2NP4/1PP3PP/R2K3R w kq - 14 16",
        ];
        for fen in fens {
            let board: Board = fen.parse().unwrap();
            let limits = SearchLimits {
                depth: Some(4),
                nodes: Some(6000),
                ..Default::default()
            };
            let res = s.search(&board, &[], &limits);
            assert!(res.best_move.is_some(), "no move for {fen}");
            s.clear_state();
        }
    }

    #[test]
    fn search_eval_matches_reference_plain_large() {
        use crate::nnue::tests::synthetic_network_large;

        let net = Arc::new(synthetic_network_large(991));
        let mut s = Searcher::new(4);
        s.set_network(Some(Arc::clone(&net)));
        s.verify_eval = true;

        let fens = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        ];
        for fen in fens {
            let board: Board = fen.parse().unwrap();
            let limits = SearchLimits {
                depth: Some(4),
                nodes: Some(6000),
                ..Default::default()
            };
            let res = s.search(&board, &[], &limits);
            assert!(res.best_move.is_some(), "no move for {fen}");
            s.clear_state();
        }
    }

    #[test]
    fn score_stop_ends_iterative_deepening_early() {
        use crate::nnue::tests::synthetic_network;

        let net = Arc::new(synthetic_network(1234));
        let mut s = Searcher::new(4);
        s.set_network(Some(net));
        let board: Board =
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1".parse().unwrap();
        let limits = SearchLimits {
            depth: Some(12),
            score_stop: Some(1),
            ..Default::default()
        };
        let res = s.search(&board, &[], &limits);
        assert!(
            res.depth >= 4 && res.depth < 12,
            "expected early stop after depth 4, got depth {}",
            res.depth
        );
    }

    #[test]
    fn search_eval_matches_reference_plain_huge() {
        use crate::nnue::tests::synthetic_network_huge;

        let net = Arc::new(synthetic_network_huge(992));
        let mut s = Searcher::new(4);
        s.set_network(Some(Arc::clone(&net)));
        s.verify_eval = true;

        let fens = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        ];
        for fen in fens {
            let board: Board = fen.parse().unwrap();
            let limits = SearchLimits {
                depth: Some(3),
                nodes: Some(3000),
                ..Default::default()
            };
            let res = s.search(&board, &[], &limits);
            assert!(res.best_move.is_some(), "no move for {fen}");
            s.clear_state();
        }
    }

    #[test]
    fn tactical_move_gen_matches_filtered_legal_gen() {
        let check = |board: &Board| {
            if !board.checkers().is_empty() {
                return;
            }
            let their_occ = board.colors(!board.side_to_move());
            let mut expected = Vec::new();
            let mut expected_meta = Vec::new();
            board.generate_moves(|pm| {
                for mv in pm {
                    let is_capture = their_occ.has(mv.to);
                    let is_ep =
                        pm.piece == Piece::Pawn && mv.from.file() != mv.to.file();
                    if is_capture || is_ep || mv.promotion.is_some() {
                        let victim = if is_capture {
                            victim_piece_occupied(board, mv.to)
                        } else {
                            None
                        };
                        expected.push(mv);
                        expected_meta.push(pack_meta(pm.piece, victim, false));
                    }
                }
                false
            });
            let mut moves = [NULL_MOVE; MAX_MOVES];
            let mut metas = [0u8; MAX_MOVES];
            let n = generate_tactical_moves(board, their_occ, &mut moves, &mut metas);
            assert_eq!(&moves[..n], &expected[..], "moves differ in {board}");
            assert_eq!(&metas[..n], &expected_meta[..], "metas differ in {board}");
        };

        // Position-rich cases: en passant, pins, promotions, checks.
        for fen in [
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
            "8/P6k/8/8/8/8/8/K7 w - - 0 1",
            "1r5k/P7/8/8/8/8/8/K7 w - - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
        ] {
            let board: Board = fen.parse().unwrap();
            check(&board);
        }

        let mut board = Board::startpos();
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        for _ in 0..4000 {
            check(&board);
            let mut legal = Vec::new();
            board.generate_moves(|pm| {
                legal.extend(pm);
                false
            });
            if legal.is_empty() || board.halfmove_clock() > 70 {
                board = Board::startpos();
                continue;
            }
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let mv = legal[(rng as usize) % legal.len()];
            board.play_unchecked(mv);
        }
    }

    #[test]
    fn threat_accumulators_match_reference_on_special_moves() {
        use crate::nnue::reference_eval;
        use crate::nnue::tests::{synthetic_threats_network, synthetic_threats_network_large};

        let nets = [
            Arc::new(synthetic_threats_network(2025)),
            Arc::new(synthetic_threats_network_large(2026)),
            Arc::new(crate::nnue::tests::synthetic_compact_threats_network(2027)),
        ];
        let lines: [(&str, &[&str]); 5] = [
            (
                "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
                &[
                    "e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8c5", "e1g1", "g8f6", "d2d3",
                    "d7d6", "c1g5", "c8g4", "h2h3", "e8g8",
                ],
            ),
            ("rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3", &["e5f6"]),
            ("8/P6k/8/8/8/8/8/K7 w - - 0 1", &["a7a8q"]),
            ("1r5k/P7/8/8/8/8/8/K7 w - - 0 1", &["a7b8n"]),
            ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", &["e1g1", "e8c8", "a1a8"]),
        ];
        for net in &nets {
            for (fen, line) in lines {
                let mut s = Searcher::new(4);
                s.set_network(Some(Arc::clone(net)));
                s.board = fen.parse().unwrap();
                s.acc_stack[0] = [Accumulator::default(); 2];
                s.acc_stack_large[0] = [AccumulatorLarge::default(); 2];
                if net.is_large() {
                    net.init_accumulators_large(&s.board, &mut s.acc_stack_large[0]);
                } else {
                    net.init_accumulators(&s.board, &mut s.acc_stack[0]);
                }
                for uci in line {
                    let mv = cozy_chess::util::parse_uci_move(&s.board, uci).unwrap();
                    let piece = s.board.piece_on(mv.from).unwrap();
                    let victim =
                        victim_piece(&s.board, mv.to, s.board.colors(!s.board.side_to_move()));
                    let tactical = victim.is_some()
                        || mv.promotion.is_some()
                        || (piece == Piece::Pawn && mv.from.file() != mv.to.file());
                    let meta = pack_meta(piece, victim, !tactical);
                    s.make_move(0, mv, meta);
                    let stm = s.board.side_to_move() as usize;
                    let incremental = if net.is_large() {
                        let acc = &s.acc_stack_large[1];
                        net.evaluate_large(&acc[stm], &acc[1 - stm])
                    } else {
                        let acc = &s.acc_stack[1];
                        net.evaluate(&s.board, &acc[stm], &acc[1 - stm])
                    };
                    let reference = reference_eval(net, &s.board);
                    assert_eq!(incremental, reference, "after {uci} in {fen}");
                    s.board_stack[0] = s.board.clone();
                    s.acc_stack[0] = s.acc_stack[1];
                    s.acc_stack_large[0] = s.acc_stack_large[1];
                }
            }
        }
    }

    #[test]
    fn threat_accumulators_match_reference_random_playout() {
        use crate::nnue::reference_eval;
        use crate::nnue::tests::{synthetic_threats_network, synthetic_threats_network_large};

        for net in [
            Arc::new(synthetic_threats_network(4242)),
            Arc::new(synthetic_threats_network_large(4243)),
            Arc::new(crate::nnue::tests::synthetic_compact_threats_network(4244)),
        ] {
            let mut s = Searcher::new(4);
            s.set_network(Some(Arc::clone(&net)));
            s.board = Board::startpos();
            s.acc_stack[0] = [Accumulator::default(); 2];
            s.acc_stack_large[0] = [AccumulatorLarge::default(); 2];
            if net.is_large() {
                net.init_accumulators_large(&s.board, &mut s.acc_stack_large[0]);
            } else {
                net.init_accumulators(&s.board, &mut s.acc_stack[0]);
            }
            let mut rng = 0x1234_5678_9ABC_DEF0u64;
            let mut plies = 0usize;
            while plies < 300 {
                let mut legal = Vec::new();
                s.board.generate_moves(|pm| {
                    legal.extend(pm);
                    false
                });
                if legal.is_empty() || s.board.halfmove_clock() > 80 {
                    break;
                }
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                let mv = legal[(rng as usize) % legal.len()];
                let piece = s.board.piece_on(mv.from).unwrap();
                let victim = victim_piece(&s.board, mv.to, s.board.colors(!s.board.side_to_move()));
                let tactical = victim.is_some()
                    || mv.promotion.is_some()
                    || (piece == Piece::Pawn && mv.from.file() != mv.to.file());
                let meta = pack_meta(piece, victim, !tactical);
                s.make_move(0, mv, meta);
                let stm = s.board.side_to_move() as usize;
                let incremental = if net.is_large() {
                    let acc = &s.acc_stack_large[1];
                    net.evaluate_large(&acc[stm], &acc[1 - stm])
                } else {
                    let acc = &s.acc_stack[1];
                    net.evaluate(&s.board, &acc[stm], &acc[1 - stm])
                };
                assert_eq!(
                    incremental,
                    reference_eval(&net, &s.board),
                    "mismatch at ply {plies} ({mv:?}) in {}",
                    s.board
                );
                s.board_stack[0] = s.board.clone();
                s.acc_stack[0] = s.acc_stack[1];
                s.acc_stack_large[0] = s.acc_stack_large[1];
                plies += 1;
            }
            assert!(plies > 50, "playout ended too early ({plies} plies)");
        }
    }

    #[test]
    fn search_eval_matches_reference_with_threats() {
        use crate::nnue::tests::{synthetic_threats_network, synthetic_threats_network_large};

        for net in [
            Arc::new(synthetic_threats_network(778)),
            Arc::new(synthetic_threats_network_large(779)),
            Arc::new(crate::nnue::tests::synthetic_compact_threats_network(780)),
        ] {
            let mut s = Searcher::new(4);
            s.set_network(Some(Arc::clone(&net)));
            s.verify_eval = true;
            let fens = [
                "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
                "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
                "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
                "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            ];
            for fen in fens {
                let board: Board = fen.parse().unwrap();
                let limits = SearchLimits {
                    depth: Some(3),
                    nodes: Some(1500),
                    ..Default::default()
                };
                let res = s.search(&board, &[], &limits);
                assert!(res.best_move.is_some(), "no move for {fen}");
                s.clear_state();
            }
        }
    }

    #[test]
    fn finds_mate_in_one() {
        let board: Board = "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1".parse().unwrap();
        let mut s = Searcher::new(4);
        let limits = SearchLimits { depth: Some(4), ..Default::default() };
        let res = s.search(&board, &[], &limits);
        assert_eq!(res.best_move.unwrap().to_string(), "a1a8");
        assert!(res.score > MATE_THRESHOLD);
    }
}
