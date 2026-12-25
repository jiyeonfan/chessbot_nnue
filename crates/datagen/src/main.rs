//! Multithreaded self-play data generation directly through the engine library.
//!
//! Games are written as viriformat (`.vf`) records by thread-local `BufWriter`s
//! into per-thread shard files, avoiding any locking in the generation loop.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Instant;

use engine::cozy_chess::{self, Board, Color, Move, Piece, Rank, Square};
use engine::eval;
use engine::nnue::{Accumulator, Network};
use engine::search::{Searcher, SearchLimits};
use viriformat::chess::board::{Board as VBoard, DrawType, GameOutcome, WinType};
use viriformat::chess::chessmove::{Move as VMove, MoveFlags};
use viriformat::chess::piece::PieceType as VPieceType;
use viriformat::chess::types::Square as VSquare;
use viriformat::dataformat::Game;

#[derive(Clone)]
struct Config {
    threads: usize,
    games: u64,
    nodes: u64,
    out: String,
    book: String,
    seed: u64,
    hash_mb: usize,
    eval: Option<String>,
    max_plies: usize,
    win_adj: i32,
    draw_adj: i32,
    win_streak: i32,
    opening_random_moves: u32,
    opening_random_max_ply: u32,
    opening_margin: i32,
    opening_candidates: u32,
    opening_quick_nodes: u64,
    mirror_augment: bool,
    syzygy: Option<String>,
    quiet: bool,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            threads: 6,
            games: 100,
            nodes: 6500,
            out: "data/selfplay.vf".to_string(),
            book: "data/book.epd".to_string(),
            seed: 1,
            hash_mb: 16,
            eval: None,
            max_plies: 400,
            win_adj: 2000,
            draw_adj: 8,
            win_streak: 6,
            opening_random_moves: 8,
            opening_random_max_ply: 20,
            opening_margin: 50,
            opening_candidates: 4,
            opening_quick_nodes: 256,
            mirror_augment: false,
            syzygy: None,
            quiet: false,
        }
    }
}

fn usage() {
    println!(
        "datagen - self-play viriformat (.vf) generator\n\
         \n\
         Options:\n\
           --threads N      worker threads (default 6)\n\
           --games N        total games to generate (default 100)\n\
           --nodes N        centre of per-move soft node limit, sampled +-25% (default 6500)\n\
           --out PATH       output shard path/prefix (default data/selfplay.vf)\n\
           --book PATH      EPD opening book (default data/book.epd)\n\
           --seed N         RNG seed (default 1)\n\
           --hash MB        transposition table per thread in MiB (default 16)\n\
           --eval PATH      optional NNUE quantised .bin (default: handcrafted eval)\n\
           --max-plies N    adjudicate as draw after N plies (default 400)\n\
           --win-adj CP     early win adjudication threshold (default 2000)\n\
           --win-streak N   consecutive plies above --win-adj before adjudicating (default 6)\n\
           --draw-adj CP    early draw adjudication threshold (default 8)\n\
           --opening-random-moves N       random top-k opening moves per game (default 8, 0 = none)\n\
           --opening-random-max-ply N     opening window in plies (default 20)\n\
           --opening-margin CP            top-k window around the best static eval (default 50)\n\
           --opening-candidates N         maximum candidate moves in the window (default 4)\n\
           --opening-quick-nodes N        nodes per shortlisted move search (default 256)\n\
           --syzygy DIR            Syzygy tablebase directory for <=5-piece adjudication (or env SYZYGY_PATH)\n\
           --mirror-augment        also write a horizontally mirrored copy of every game (doubles training data)\n\
           --quiet          suppress progress output\n\
           --help"
    );
}

fn parse_args() -> Config {
    let mut cfg = Config::default();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        let mut next = || -> String {
            i += 1;
            args.get(i).cloned().unwrap_or_else(|| {
                eprintln!("missing value for {arg}");
                std::process::exit(2);
            })
        };
        match arg {
            "--threads" => cfg.threads = next().parse().unwrap_or(6).max(1),
            "--games" => cfg.games = next().parse().unwrap_or(100),
            "--nodes" => cfg.nodes = next().parse().unwrap_or(6500).max(16),
            "--out" => cfg.out = next(),
            "--book" => cfg.book = next(),
            "--seed" => cfg.seed = next().parse().unwrap_or(1),
            "--hash" => cfg.hash_mb = next().parse().unwrap_or(16).max(1),
            "--eval" => cfg.eval = Some(next()),
            "--max-plies" => cfg.max_plies = next().parse().unwrap_or(400).max(4),
            "--win-adj" => cfg.win_adj = next().parse().unwrap_or(2000),
            "--win-streak" => cfg.win_streak = next().parse().unwrap_or(6).max(1),
            "--draw-adj" => cfg.draw_adj = next().parse().unwrap_or(8),
            "--opening-random-moves" => {
                cfg.opening_random_moves = next().parse().unwrap_or(8)
            }
            "--opening-random-max-ply" => {
                cfg.opening_random_max_ply = next().parse().unwrap_or(20)
            }
            "--opening-margin" => cfg.opening_margin = next().parse().unwrap_or(50),
            "--opening-candidates" => {
                cfg.opening_candidates = next().parse().unwrap_or(4).max(1)
            }
            "--opening-quick-nodes" => {
                cfg.opening_quick_nodes = next().parse().unwrap_or(256).max(16)
            }
            "--mirror-augment" => cfg.mirror_augment = true,
            "--syzygy" => cfg.syzygy = Some(next()),
            "--quiet" => cfg.quiet = true,
            "--help" | "-h" => {
                usage();
                std::process::exit(0);
            }
            other => {
                eprintln!("unknown argument: {other}");
                usage();
                std::process::exit(2);
            }
        }
        i += 1;
    }
    cfg
}

struct Rng {
    state: u64,
}

impl Rng {
    fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03,
        }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    #[inline]
    fn range(&mut self, n: u64) -> u64 {
        if n <= 1 {
            return 0;
        }
        self.next_u64() % n
    }
}

fn parse_book_line(line: &str) -> Option<Board> {
    let trimmed = line.trim();
    if trimmed.is_empty() || trimmed.starts_with('#') {
        return None;
    }
    let tokens: Vec<&str> = trimmed.split_whitespace().collect();
    if tokens.len() < 4 {
        return None;
    }
    let mut hmvc = "0";
    let mut fmvn = "1";
    // Plain FEN with 6 fields.
    if tokens.len() >= 6 && tokens[4].parse::<u32>().is_ok() && tokens[5].parse::<u32>().is_ok() {
        hmvc = tokens[4];
        fmvn = tokens[5];
    } else {
        // EPD operations: look for hmvc / fmvn operands.
        let mut k = 4;
        while k + 1 < tokens.len() {
            match tokens[k] {
                "hmvc" => {
                    let value = tokens[k + 1].trim_end_matches(';');
                    if value.parse::<u32>().is_ok() {
                        hmvc = value;
                    }
                }
                "fmvn" => {
                    let value = tokens[k + 1].trim_end_matches(';');
                    if value.parse::<u32>().is_ok() {
                        fmvn = value;
                    }
                }
                _ => {}
            }
            k += 1;
        }
    }
    let fen = format!("{} {} {} {} {} {}", tokens[0], tokens[1], tokens[2], tokens[3], hmvc, fmvn);
    fen.parse::<Board>().ok()
}

/// Opening book stored as raw text plus line byte ranges. FENs are parsed only
/// for the positions actually drawn, avoiding parsing the whole (multi-million
/// line) book at every datagen startup.
struct Book {
    text: String,
    lines: Vec<(u32, u32)>,
}

impl Book {
    fn len(&self) -> usize {
        self.lines.len()
    }

    fn parse_at(&self, idx: usize) -> Option<Board> {
        let (start, end) = self.lines[idx];
        parse_book_line(&self.text[start as usize..end as usize])
    }

    fn random_board(&self, rng: &mut Rng) -> Board {
        for _ in 0..self.lines.len() {
            let idx = rng.range(self.lines.len() as u64) as usize;
            if let Some(board) = self.parse_at(idx) {
                return board;
            }
        }
        Board::startpos()
    }
}

fn load_book(path: &str) -> Book {
    let text = match fs::read_to_string(path) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("warning: could not open opening book '{path}': {e}; using startpos");
            let text = String::from("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
            let len = text.len() as u32;
            return Book { text, lines: vec![(0, len)] };
        }
    };
    let mut lines = Vec::new();
    let mut offset = 0usize;
    for line in text.split('\n') {
        let trimmed = line.trim();
        if !trimmed.is_empty() && !trimmed.starts_with('#') {
            lines.push((offset as u32, (offset + line.len()) as u32));
        }
        offset += line.len() + 1;
    }
    if lines.is_empty() {
        eprintln!("warning: opening book '{path}' contained no valid positions; using startpos");
        let text = String::from("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
        let len = text.len() as u32;
        return Book { text, lines: vec![(0, len)] };
    }
    Book { text, lines }
}

/// Converts a cozy-chess move (castling encoded as king-captures-rook) into
/// viriformat's move encoding.
fn to_viri_move(board: &Board, mv: Move) -> VMove {
    let from = VSquare::new(mv.from as u8).expect("valid square");
    let to = VSquare::new(mv.to as u8).expect("valid square");
    if let Some(promo) = mv.promotion {
        let pt = match promo {
            Piece::Knight => VPieceType::Knight,
            Piece::Bishop => VPieceType::Bishop,
            Piece::Rook => VPieceType::Rook,
            Piece::Queen => VPieceType::Queen,
            _ => unreachable!("invalid promotion piece"),
        };
        return VMove::new_with_promo(from, to, pt);
    }
    let us = board.side_to_move();
    if board.color_on(mv.to) == Some(us) {
        // cozy encodes castling as king capturing own rook; viriformat marks it with Castle flag.
        return VMove::new_with_flags(from, to, MoveFlags::Castle);
    }
    let moved = board.piece_on(mv.from);
    if moved == Some(Piece::Pawn)
        && mv.from.file() != mv.to.file()
        && board.color_on(mv.to).is_none()
    {
        return VMove::new_with_flags(from, to, MoveFlags::EnPassant);
    }
    VMove::new(from, to)
}

/// Builds a standard (non-Shredder) FEN from a cozy-chess board. cozy's
/// `Display` only prints the piece placement unless the alternate flag is
/// used, and the alternate form uses Shredder-FEN castling letters that
/// viriformat's parser rejects unless chess960 mode is enabled.
fn board_to_fen(board: &Board) -> String {
    let placement = format!("{board}");
    let stm = if board.side_to_move() == Color::White { 'w' } else { 'b' };
    let mut castle = String::new();
    for color in [Color::White, Color::Black] {
        let rights = board.castle_rights(color);
        let (short, long) = if color == Color::White { ('K', 'Q') } else { ('k', 'q') };
        if rights.short.is_some() {
            castle.push(short);
        }
        if rights.long.is_some() {
            castle.push(long);
        }
    }
    if castle.is_empty() {
        castle.push('-');
    }
    let ep = match board.en_passant() {
        Some(file) => {
            let rank = Rank::Third.relative_to(!board.side_to_move());
            Square::new(file, rank).to_string()
        }
        None => "-".to_string(),
    };
    format!(
        "{placement} {stm} {castle} {ep} {} {}",
        board.halfmove_clock(),
        board.fullmove_number()
    )
}

fn to_viri_board(board: &Board) -> VBoard {
    let fen = board_to_fen(board);
    let mut vb = VBoard::new();
    vb.set_from_fen(&fen)
        .unwrap_or_else(|e| panic!("failed to convert board FEN '{fen}': {e}"));
    vb
}

#[derive(Default)]
struct Stats {
    games: u64,
    positions: u64,
    white_wins: u64,
    black_wins: u64,
    draws: u64,
    nodes: u64,
}

fn is_insufficient_material(board: &Board) -> bool {
    if !board.pieces(Piece::Pawn).is_empty()
        || !board.pieces(Piece::Rook).is_empty()
        || !board.pieces(Piece::Queen).is_empty()
    {
        return false;
    }
    let knights = board.pieces(Piece::Knight).len();
    let bishops = board.pieces(Piece::Bishop).len();
    if knights + bishops <= 1 {
        return true;
    }
    if knights == 0 && bishops == 2 {
        let mut it = board.pieces(Piece::Bishop).iter();
        let a = it.next().unwrap() as usize;
        let b = it.next().unwrap() as usize;
        if ((a ^ (a >> 3)) & 1) == ((b ^ (b >> 3)) & 1) {
            return true;
        }
    }
    false
}

/// Deterministic 64-bit finaliser (SplitMix64) used by the HyperLogLog sketch.
#[inline]
fn mix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// HyperLogLog cardinality estimator (2^14 registers, ~1.6% relative error)
/// used to report how many distinct positions a datagen run recorded.
struct HyperLogLog {
    regs: Vec<u8>,
}

impl HyperLogLog {
    const PRECISION: u32 = 14;

    fn new() -> Self {
        Self { regs: vec![0u8; 1 << Self::PRECISION] }
    }

    #[inline]
    fn add(&mut self, hash: u64) {
        let h = mix64(hash);
        let idx = (h & ((1 << Self::PRECISION) - 1)) as usize;
        let w = h >> Self::PRECISION;
        let rank = if w == 0 {
            (64 - Self::PRECISION) as u8 + 1
        } else {
            (w.leading_zeros() - Self::PRECISION) as u8 + 1
        };
        if rank > self.regs[idx] {
            self.regs[idx] = rank;
        }
    }

    fn merge(&mut self, other: &Self) {
        for (a, b) in self.regs.iter_mut().zip(other.regs.iter()) {
            if *b > *a {
                *a = *b;
            }
        }
    }

    fn estimate(&self) -> u64 {
        let m = self.regs.len() as f64;
        let zeros = self.regs.iter().filter(|&&r| r == 0).count() as f64;
        let alpha = 0.7213 / (1.0 + 1.079 / m);
        let sum: f64 = self.regs.iter().map(|&r| 2f64.powi(-(r as i32))).sum();
        let raw = alpha * m * m / sum;
        // Small-range correction (linear counting) when many registers are empty.
        if raw <= 2.5 * m && zeros > 0.0 {
            (m * (m / zeros).ln()).round() as u64
        } else {
            raw.round() as u64
        }
    }
}

/// Picks a random move among the top `candidates` legal moves within `margin`
/// cp of the best move, mirroring Stockfish's gensfen `random_multi_pv` +
/// `random_multi_pv_diff`: every legal move is ranked by static eval, the top
/// few are verified with a tiny fixed-node search, and one of the best is
/// chosen uniformly at random.
fn random_top_move(
    searcher: &mut Searcher,
    board: &Board,
    history: &[u64],
    rng: &mut Rng,
    candidates: u32,
    margin: i32,
    quick_nodes: u64,
) -> Option<Move> {
    let mut legal = [Move { from: Square::A1, to: Square::A1, promotion: None }; 256];
    let mut count = 0usize;
    board.generate_moves(|pm| {
        for mv in pm {
            if count < legal.len() {
                legal[count] = mv;
                count += 1;
            }
        }
        false
    });
    if count == 0 {
        return None;
    }
    if candidates <= 1 {
        return Some(legal[0]);
    }
    // Stage 1: static eval shortlist (top 8 within 150 cp of the best static move).
    let net = searcher.net.clone();
    let mut scored: Vec<(i32, Move)> = Vec::with_capacity(count);
    for &mv in &legal[..count] {
        let mut child = board.clone();
        child.play_unchecked(mv);
        let stm = child.side_to_move();
        let value = match child.status() {
            cozy_chess::GameStatus::Ongoing => match net.as_deref() {
                Some(n) => {
                    let mut acc = [Accumulator::default(); 2];
                    n.init_accumulators(&child, &mut acc);
                    n.evaluate(&child, &acc[stm as usize], &acc[1 - stm as usize])
                }
                None => eval::evaluate(&child),
            },
            cozy_chess::GameStatus::Won => return Some(mv), // immediate mate
            cozy_chess::GameStatus::Drawn => 0,
        };
        // Negate: `value` is from the child side to move (the opponent).
        scored.push((-value, mv));
    }
    scored.sort_by(|a, b| b.0.cmp(&a.0));
    let best_static = scored[0].0;
    let shortlist: Vec<Move> = scored
        .iter()
        .filter(|(s, _)| *s >= best_static - 150)
        .take(8)
        .map(|&(_, mv)| mv)
        .collect();

    // Stage 2: quick search for each shortlisted move, from the mover's view.
    let mut searched: Vec<(i32, Move)> = Vec::with_capacity(shortlist.len());
    for mv in shortlist {
        let mut child = board.clone();
        child.play_unchecked(mv);
        let mut hist: Vec<u64> = Vec::with_capacity(history.len() + 1);
        hist.extend_from_slice(history);
        hist.push(board.hash());
        searcher.reset_stop();
        let limits = SearchLimits {
            soft_nodes: Some(quick_nodes),
            nodes: Some(quick_nodes.saturating_mul(3)),
            ..Default::default()
        };
        let res = searcher.search(&child, &hist, &limits);
        searched.push((-res.score, mv));
    }
    searched.sort_by(|a, b| b.0.cmp(&a.0));
    let best = searched[0].0;
    let mut pool: Vec<Move> = searched
        .iter()
        .filter(|(s, _)| *s >= best - margin)
        .take(candidates as usize)
        .map(|&(_, mv)| mv)
        .collect();
    if pool.is_empty() {
        pool.push(searched[0].1);
    }
    Some(pool[rng.range(pool.len() as u64) as usize])
}

fn make_viri_game(board: &Board, moves: &[(VMove, i16)], outcome: GameOutcome) -> Game {
    let vboard = to_viri_board(board);
    let mut game = Game::new(&vboard);
    for &(mv, eval) in moves {
        game.add_move(mv, eval);
    }
    game.set_outcome(outcome);
    game
}

/// Mirrors a FEN horizontally (files a<->h, castling K<->Q / k<->q, ep file flipped).
fn mirror_fen(fen: &str) -> String {
    let p: Vec<&str> = fen.split_whitespace().collect();
    if p.is_empty() {
        return fen.to_string();
    }
    let rows: Vec<String> = p[0]
        .split('/')
        .map(|row| {
            let mut squares: Vec<char> = Vec::with_capacity(8);
            for ch in row.chars() {
                if let Some(d) = ch.to_digit(10) {
                    for _ in 0..d {
                        squares.push('.');
                    }
                } else {
                    squares.push(ch);
                }
            }
            squares.reverse();
            let mut out = String::new();
            let mut empty = 0usize;
            for ch in squares {
                if ch == '.' {
                    empty += 1;
                } else {
                    if empty > 0 {
                        out.push_str(&empty.to_string());
                        empty = 0;
                    }
                    out.push(ch);
                }
            }
            if empty > 0 {
                out.push_str(&empty.to_string());
            }
            out
        })
        .collect();
    let stm = p.get(1).copied().unwrap_or("w");
    let orig = p.get(2).copied().unwrap_or("-");
    let mut castle = String::new();
    if orig.contains('Q') {
        castle.push('K');
    }
    if orig.contains('K') {
        castle.push('Q');
    }
    if orig.contains('q') {
        castle.push('k');
    }
    if orig.contains('k') {
        castle.push('q');
    }
    if castle.is_empty() {
        castle.push('-');
    }
    let ep = match p.get(3).copied().unwrap_or("-") {
        "-" => "-".to_string(),
        sq => {
            let b = sq.as_bytes();
            let file = (b[0].saturating_sub(b'a')) as u8;
            format!("{}{}", (b'a' + (7 - file)) as char, b[1] as char)
        }
    };
    format!(
        "{} {} {} {} {} {}",
        rows.join("/"),
        stm,
        castle,
        ep,
        p.get(4).copied().unwrap_or("0"),
        p.get(5).copied().unwrap_or("1")
    )
}

/// Mirrors a viriformat move horizontally (file bits flipped; flags preserved).
fn mirror_viri_move(mv: VMove) -> VMove {
    let from = VSquare::new((mv.from().index() ^ 7) as u8).expect("valid mirrored from");
    let to = VSquare::new((mv.to().index() ^ 7) as u8).expect("valid mirrored to");
    if let Some(pt) = mv.promotion_type() {
        VMove::new_with_promo(from, to, pt)
    } else if mv.is_castle() {
        VMove::new_with_flags(from, to, MoveFlags::Castle)
    } else if mv.is_ep() {
        VMove::new_with_flags(from, to, MoveFlags::EnPassant)
    } else {
        VMove::new(from, to)
    }
}

/// Returns a horizontally mirrored copy of the game, or `None` if the game
/// contains a castling move: mirrored castling rights are not legal standard
/// chess (kings are not on the e-file), so such games cannot be mirrored.
fn make_mirrored_game(
    initial_board: &Board,
    moves: &[(VMove, i16)],
    outcome: GameOutcome,
) -> Option<Game> {
    if moves.iter().any(|(mv, _)| mv.is_castle()) {
        return None;
    }
    let fen = board_to_fen(initial_board);
    let mirrored_fen = mirror_fen(&fen);
    let mirrored_board: Board = mirrored_fen
        .parse()
        .unwrap_or_else(|e| panic!("bad mirrored FEN '{mirrored_fen}': {e}"));
    let mirrored_moves: Vec<(VMove, i16)> = moves
        .iter()
        .map(|&(mv, ev)| (mirror_viri_move(mv), ev))
        .collect();
    Some(make_viri_game(&mirrored_board, &mirrored_moves, outcome))
}

fn play_game(
    searcher: &mut Searcher,
    book: &Book,
    rng: &mut Rng,
    cfg: &Config,
) -> (Game, Option<Game>, Stats, HyperLogLog) {
    // Pick a random opening-book position. Opening diversity comes from
    // randomized top-k moves during the first plies of each game (Stockfish
    // gensfen style) instead of uniformly random opening plies.
    let start = book.random_board(rng);
    let mut board = start;
    let mut history: Vec<u64> = Vec::with_capacity(cfg.max_plies + 16);
    let mut counts: HashMap<u64, u32> = HashMap::new();
    counts.insert(board.hash(), 1);
    let mut hll = HyperLogLog::new();

    if board.status() != cozy_chess::GameStatus::Ongoing || is_insufficient_material(&board) {
        // Degenerate opening result: return an empty draw game (no moves).
        let game = make_viri_game(&board, &[], GameOutcome::Draw(DrawType::Adjudication));
        return (game, None, Stats { games: 1, draws: 1, ..Default::default() }, hll);
    }

    let initial_board = board.clone();
    let mut moves: Vec<(VMove, i16)> = Vec::with_capacity(cfg.max_plies);
    let mut nodes_used = 0u64;
    let mut white_eval_streak = 0i32;
    let mut black_eval_streak = 0i32;
    let mut draw_streak = 0i32;
    let mut outcome: Option<GameOutcome> = None;
    let mut random_moves_left = cfg.opening_random_moves;

    for ply in 0..cfg.max_plies {
        let lo = (cfg.nodes * 3 / 4).max(8);
        let hi = (cfg.nodes * 5 / 4).max(lo);
        let soft = lo + rng.range(hi - lo + 1);
        let limits = SearchLimits {
            soft_nodes: Some(soft),
            nodes: Some(soft.saturating_mul(3)),
            ..Default::default()
        };
        searcher.reset_stop();
        let res = searcher.search(&board, &history, &limits);
        nodes_used += res.nodes;
        let Some(best) = res.best_move else {
            // No legal move at our own turn; shouldn't happen because status is checked,
            // but adjudicate defensively.
            outcome = Some(GameOutcome::Draw(DrawType::Stalemate));
            break;
        };

        let stm = board.side_to_move();
        // Randomized top-k opening move selection (Stockfish gensfen-style):
        // within the opening window, pick a uniformly random move among the
        // top candidates within `opening_margin` cp of the best static move.
        let mut chosen = best;
        if (ply as u32) < cfg.opening_random_max_ply && random_moves_left > 0 {
            let remaining_plies = cfg.opening_random_max_ply - ply as u32;
            if rng.range(u64::from(remaining_plies)) < u64::from(random_moves_left) {
                random_moves_left -= 1;
                if let Some(mv) = random_top_move(
                    searcher,
                    &board,
                    &history,
                    rng,
                    cfg.opening_candidates,
                    cfg.opening_margin,
                    cfg.opening_quick_nodes,
                ) {
                    chosen = mv;
                }
            }
        }

        let score_stm = res.score;
        let score_white = if stm == Color::Black { -score_stm } else { score_stm };
        let eval_clamped = score_white.clamp(-30_000, 30_000) as i16;
        hll.add(board.hash());
        moves.push((to_viri_move(&board, chosen), eval_clamped));

        let mate_found = score_stm.abs() > 29_000;
        let forced_winner_white = score_stm > 0 && stm == Color::White
            || score_stm < 0 && stm == Color::Black;

        history.push(board.hash());
        board.play_unchecked(chosen);
        let key = board.hash();
        let count = counts.entry(key).or_insert(0);
        *count += 1;

        // Position-level termination: checkmate, stalemate, 50-move rule.
        match board.status() {
            cozy_chess::GameStatus::Won => {
                let white_wins = board.side_to_move() == Color::Black;
                outcome = Some(if white_wins {
                    GameOutcome::WhiteWin(WinType::Mate)
                } else {
                    GameOutcome::BlackWin(WinType::Mate)
                });
                break;
            }
            cozy_chess::GameStatus::Drawn => {
                outcome = Some(GameOutcome::Draw(DrawType::FiftyMoves));
                break;
            }
            cozy_chess::GameStatus::Ongoing => {}
        }
        if is_insufficient_material(&board) {
            outcome = Some(GameOutcome::Draw(DrawType::InsufficientMaterial));
            break;
        }
        if *count >= 3 {
            outcome = Some(GameOutcome::Draw(DrawType::Repetition));
            break;
        }
        if let Some(sy) = searcher.syzygy.as_deref() {
            if let Some(sign) = sy.probe_wdl_signum(&board) {
                let stm2 = board.side_to_move();
                outcome = Some(match sign {
                    1 => {
                        if stm2 == Color::White {
                            GameOutcome::WhiteWin(WinType::Adjudication)
                        } else {
                            GameOutcome::BlackWin(WinType::Adjudication)
                        }
                    }
                    -1 => {
                        if stm2 == Color::White {
                            GameOutcome::BlackWin(WinType::Adjudication)
                        } else {
                            GameOutcome::WhiteWin(WinType::Adjudication)
                        }
                    }
                    _ => GameOutcome::Draw(DrawType::Adjudication),
                });
                break;
            }
        }

        // Early adjudication.
        if mate_found {
            outcome = Some(if forced_winner_white {
                GameOutcome::WhiteWin(WinType::Adjudication)
            } else {
                GameOutcome::BlackWin(WinType::Adjudication)
            });
            break;
        }
        if score_white >= cfg.win_adj {
            white_eval_streak += 1;
            black_eval_streak = 0;
            if white_eval_streak >= cfg.win_streak {
                outcome = Some(GameOutcome::WhiteWin(WinType::Adjudication));
                break;
            }
        } else if score_white <= -cfg.win_adj {
            black_eval_streak += 1;
            white_eval_streak = 0;
            if black_eval_streak >= cfg.win_streak {
                outcome = Some(GameOutcome::BlackWin(WinType::Adjudication));
                break;
            }
        } else {
            white_eval_streak = 0;
            black_eval_streak = 0;
        }
        if score_white.abs() <= cfg.draw_adj {
            draw_streak += 1;
            if draw_streak >= 40 {
                outcome = Some(GameOutcome::Draw(DrawType::Adjudication));
                break;
            }
        } else {
            draw_streak = 0;
        }
    }

    let outcome = outcome.unwrap_or(GameOutcome::Draw(DrawType::Adjudication));
    let mut stats = Stats {
        games: 1,
        positions: moves.len() as u64,
        nodes: nodes_used,
        ..Default::default()
    };
    match outcome {
        GameOutcome::WhiteWin(_) => stats.white_wins = 1,
        GameOutcome::BlackWin(_) => stats.black_wins = 1,
        _ => stats.draws = 1,
    }
    let game = make_viri_game(&initial_board, &moves, outcome);
    let mirror = if cfg.mirror_augment {
        make_mirrored_game(&initial_board, &moves, outcome)
    } else {
        None
    };
    (game, mirror, stats, hll)
}

fn shard_paths(cfg: &Config) -> Vec<String> {
    if cfg.threads == 1 {
        vec![cfg.out.clone()]
    } else {
        let stem = cfg.out.strip_suffix(".vf").unwrap_or(&cfg.out);
        (0..cfg.threads).map(|i| format!("{stem}-t{i}.vf")).collect()
    }
}

fn main() {
    let cfg = parse_args();
    let book = Arc::new(load_book(&cfg.book));
    let network = match &cfg.eval {
        Some(path) => match Network::from_file(path) {
            Ok(n) => Some(n),
            Err(e) => {
                eprintln!("error loading EvalFile '{path}': {e}");
                std::process::exit(1);
            }
        },
        None => None,
    };

    let syzygy_path = cfg
        .syzygy
        .clone()
        .or_else(|| std::env::var("SYZYGY_PATH").ok().filter(|p| !p.is_empty()));
    let syzygy = match syzygy_path.as_deref() {
        Some(path) => match engine::syzygy::Syzygy::load(path) {
            Ok(s) => Some(s),
            Err(e) => {
                eprintln!("warning: SyzygyPath '{path}' ignored: {e}");
                None
            }
        },
        None => None,
    };

    let paths = shard_paths(&cfg);
    for p in &paths {
        if let Some(parent) = Path::new(p).parent() {
            if !parent.as_os_str().is_empty() {
                let _ = fs::create_dir_all(parent);
            }
        }
    }

    if !cfg.quiet {
        println!(
            "datagen: threads={} games={} soft_nodes={}..{} out={} book={} positions={} eval={}",
            cfg.threads,
            cfg.games,
            cfg.nodes * 3 / 4,
            cfg.nodes * 5 / 4,
            cfg.out,
            cfg.book,
            book.len(),
            cfg.eval.as_deref().unwrap_or("handcrafted")
        );
    }

    let start_all = Instant::now();
    let next_game = Arc::new(AtomicU64::new(0));
    let mut handles = Vec::new();
    for tid in 0..cfg.threads {
        let cfg_t = cfg.clone();
        let book_t = Arc::clone(&book);
        let net_t = network.clone();
        let syzygy_t = syzygy.clone();
        let next_game_t = Arc::clone(&next_game);
        let path = paths[tid].clone();
        let seed_t = cfg.seed.wrapping_add((tid as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        handles.push(thread::spawn(move || -> (Stats, u64, HyperLogLog) {
            let t0 = Instant::now();
            let file = File::create(&path).unwrap_or_else(|e| panic!("cannot create '{path}': {e}"));
            let mut writer = BufWriter::with_capacity(1 << 20, file);
            let mut rng = Rng::new(seed_t);
            let mut searcher = Searcher::new(cfg_t.hash_mb);
            searcher.set_network(net_t);
            searcher.set_syzygy(syzygy_t);
            searcher.print_info = false;
            searcher.reuse_tt_between_searches = true;
            let mut stats = Stats::default();
            let mut hll = HyperLogLog::new();
            // Dynamic scheduling: threads pull the next game index so they
            // finish together instead of idling behind the slowest shard.
            loop {
                let game_idx = next_game_t.fetch_add(1, Ordering::Relaxed);
                if game_idx >= cfg_t.games {
                    break;
                }
                let (game, mirror, gstats, ghll) =
                    play_game(&mut searcher, &book_t, &mut rng, &cfg_t);
                hll.merge(&ghll);
                game.serialise_into(&mut writer)
                    .unwrap_or_else(|e| panic!("failed to write shard '{path}': {e}"));
                if let Some(mg) = mirror {
                    mg.serialise_into(&mut writer)
                        .unwrap_or_else(|e| panic!("failed to write shard '{path}': {e}"));
                }
                // Flush completed games so shards stay valid on interruption.
                writer.flush().ok();
                stats.games += gstats.games;
                stats.positions += gstats.positions;
                stats.white_wins += gstats.white_wins;
                stats.black_wins += gstats.black_wins;
                stats.draws += gstats.draws;
                stats.nodes += gstats.nodes;
            }
            let ms = t0.elapsed().as_millis() as u64;
            if !cfg_t.quiet {
                let pps = if ms > 0 { stats.positions * 1000 / ms } else { 0 };
                println!(
                    "thread {tid}: games={} positions={} nodes={} time={}ms pos/s={} w/d/l={}/{}/{} shard={}",
                    stats.games,
                    stats.positions,
                    stats.nodes,
                    ms,
                    pps,
                    stats.white_wins,
                    stats.draws,
                    stats.black_wins,
                    path
                );
            }
            (stats, ms, hll)
        }));
    }

    let mut total = Stats::default();
    let mut total_hll = HyperLogLog::new();
    let mut max_ms = 0u64;
    for h in handles {
        match h.join() {
            Ok((s, ms, hll)) => {
                total.games += s.games;
                total.positions += s.positions;
                total.nodes += s.nodes;
                total.white_wins += s.white_wins;
                total.black_wins += s.black_wins;
                total.draws += s.draws;
                max_ms = max_ms.max(ms);
                total_hll.merge(&hll);
            }
            Err(_) => {
                eprintln!("a datagen worker panicked");
                std::process::exit(1);
            }
        }
    }
    let elapsed_ms = start_all.elapsed().as_millis().max(1) as u64;
    let pos_per_sec = total.positions * 1000 / elapsed_ms;
    let games_per_sec_x1000 = total.games * 1_000_000 / elapsed_ms;
    if !cfg.quiet {
        println!(
            "TOTAL threads={} games={} positions={} nodes={} time={}ms pos/s={} games/s={}.{:03} w/d/l={}/{}/{} unique_pos~={} (slowest_thread={}ms)",
            cfg.threads,
            total.games,
            total.positions,
            total.nodes,
            elapsed_ms,
            pos_per_sec,
            games_per_sec_x1000 / 1000,
            games_per_sec_x1000 % 1000,
            total.white_wins,
            total.draws,
            total.black_wins,
            total_hll.estimate(),
            max_ms
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn move_conversion_roundtrips_castling_and_promotion() {
        // Castling: cozy encodes king-captures-rook; viriformat expects Castle flag.
        let b: Board = "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1".parse().unwrap();
        let mv = cozy_chess::util::parse_uci_move(&b, "e1g1").unwrap();
        let vm = to_viri_move(&b, mv);
        assert!(vm.is_castle());
        assert_eq!(vm.from().index() as u8, Square::E1 as u8);
        assert_eq!(vm.to().index() as u8, Square::H1 as u8);

        // Promotion.
        let b: Board = "8/P7/8/8/8/8/8/k6K w - - 0 1".parse().unwrap();
        let mv = cozy_chess::util::parse_uci_move(&b, "a7a8q").unwrap();
        let vm = to_viri_move(&b, mv);
        assert!(vm.is_promo());
        assert_eq!(vm.promotion_type(), Some(VPieceType::Queen));

        // En passant.
        let b: Board = "8/8/8/3pP3/8/8/8/k6K w - d6 0 1".parse().unwrap();
        let mv = cozy_chess::util::parse_uci_move(&b, "e5d6").unwrap();
        let vm = to_viri_move(&b, mv);
        assert!(vm.is_ep());
    }

    #[test]
    fn viriformat_game_roundtrip_and_legality() {
        let mut board = Board::startpos();
        let mut moves = Vec::new();
        // 1. e4 e5 2. Qh5 Nc6 3. Bc4 Nf6 4. Qxf7# (mate)
        for uci in ["e2e4", "e7e5", "d1h5", "b8c6", "f1c4", "g8f6", "h5f7"] {
            let mv = cozy_chess::util::parse_uci_move(&board, uci).unwrap();
            moves.push((to_viri_move(&board, mv), 25i16));
            board.play_unchecked(mv);
        }
        assert_eq!(board.status(), cozy_chess::GameStatus::Won);
        let game = make_viri_game(&Board::startpos(), &moves, GameOutcome::WhiteWin(WinType::Mate));
        let mut bytes = Vec::new();
        game.serialise_into(&mut bytes).unwrap();
        let decoded = Game::deserialise_from(&mut std::io::Cursor::new(&bytes), Vec::new()).unwrap();
        assert_eq!(decoded, game);
        assert_eq!(decoded.len(), 7);
        // Unpacking and stepping through the game must not panic in debug builds.
        let (mut vb, _, wdl, _) = decoded.initial_position.unpack();
        assert_eq!(wdl, 2);
        for mv in decoded.moves() {
            assert!(vb.legal_moves().contains(&mv), "move {mv:?} not legal");
            vb.make_move_simple(mv);
        }
    }

    #[test]
    fn mirror_fen_and_game_roundtrip() {
        assert_eq!(
            mirror_fen("4k3/8/8/8/8/8/8/R3K2R w KQ - 0 1"),
            "3k4/8/8/8/8/8/8/R2K3R w KQ - 0 1"
        );
        let ep_fen = "4k3/8/8/8/3pP3/8/8/4K3 b - d6 0 1";
        assert_eq!(mirror_fen(ep_fen), "3k4/8/8/8/3Pp3/8/8/3K4 b - e6 0 1");
        // Mirroring twice is the identity.
        for fen in [
            "4k3/8/8/8/8/8/8/R3K2R w KQ - 0 1",
            ep_fen,
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        ] {
            assert_eq!(mirror_fen(&mirror_fen(fen)), fen);
        }
        // Mirror a full game (without castling) and step through the moved list.
        let mut board = Board::startpos();
        let mut moves = Vec::new();
        for uci in ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8c5", "d2d3", "d7d6", "b1c3", "g8f6"] {
            let mv = cozy_chess::util::parse_uci_move(&board, uci).unwrap();
            moves.push((to_viri_move(&board, mv), 25i16));
            board.play_unchecked(mv);
        }
        let mirrored = make_mirrored_game(
            &Board::startpos(),
            &moves,
            GameOutcome::Draw(DrawType::Adjudication),
        )
        .expect("non-castling game should be mirrorable");
        let mut bytes = Vec::new();
        mirrored.serialise_into(&mut bytes).unwrap();
        let decoded = Game::deserialise_from(&mut std::io::Cursor::new(&bytes), Vec::new()).unwrap();
        let (mut vb, _, _, _) = decoded.initial_position.unpack();
        assert_eq!(vb.to_string(), mirror_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"));
        assert_eq!(decoded.len(), 10);
        for mv in decoded.moves() {
            assert!(vb.legal_moves().contains(&mv), "mirrored move {mv:?} not legal");
            vb.make_move_simple(mv);
        }
        // Games containing castling are not mirrored.
        let mut board = Board::startpos();
        let mut castle_moves = Vec::new();
        for uci in ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8c5", "e1g1"] {
            let mv = cozy_chess::util::parse_uci_move(&board, uci).unwrap();
            castle_moves.push((to_viri_move(&board, mv), 25i16));
            board.play_unchecked(mv);
        }
        assert!(make_mirrored_game(
            &Board::startpos(),
            &castle_moves,
            GameOutcome::Draw(DrawType::Adjudication)
        )
        .is_none());
    }

    #[test]
    fn epd_parser_handles_ops() {
        let b = parse_book_line("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - bm e4; id \"start\";").unwrap();
        assert_eq!(b, Board::startpos());
        let b = parse_book_line("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - hmvc 4; fmvn 3;").unwrap();
        assert_eq!(b.halfmove_clock(), 4);
        assert_eq!(b.fullmove_number(), 3);
    }
}
