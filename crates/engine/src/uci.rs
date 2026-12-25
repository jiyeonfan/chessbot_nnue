//! Minimal UCI protocol front-end.
//!
//! Supports `uci`, `isready`, `ucinewgame`, `position`, `go`, `stop`, `quit`
//! and the `Hash`, `Threads`, `EvalFile` and `Move Overhead` options.
//! Search runs on a worker thread so `stop` and `isready` are handled while
//! the engine is thinking.

use std::io::{self, BufRead, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;
use std::thread;

use cozy_chess::util::{display_uci_move, parse_uci_move};
use cozy_chess::Board;

use crate::nnue::Network;
use crate::policy::Policy;
use crate::syzygy::Syzygy;
use crate::search::{Searcher, SearchLimits};

pub const ENGINE_NAME: &str = "Chessbot 0.1";
pub const ENGINE_AUTHOR: &str = "chessbot";

pub fn emit(line: &str) {
    let stdout = io::stdout();
    let mut lock = stdout.lock();
    let _ = writeln!(lock, "{line}");
    let _ = lock.flush();
}

pub struct UciEngine {
    board: Board,
    history: Vec<u64>,
    searcher: Option<Searcher>,
    pending: Option<Receiver<Searcher>>,
    stop: Arc<AtomicBool>,
    hash_mb: usize,
    threads: usize,
    network: Option<Arc<Network>>,
    syzygy: Option<Arc<Syzygy>>,
    syzygy_dtz: bool,
    policy: Option<Arc<Policy>>,
    move_overhead_ms: u64,
}

impl UciEngine {
    pub fn new() -> Self {
        let hash_mb = 64;
        let mut searcher = Searcher::new(hash_mb);
        let policy = std::env::var("POLICY_FILE")
            .ok()
            .filter(|p| !p.is_empty())
            .and_then(|p| match Policy::load(&p) {
                Ok(pol) => Some(pol),
                Err(e) => {
                    eprintln!("PolicyFile env ignored: {e}");
                    None
                }
            });
        searcher.set_policy(policy.clone());
        let stop = searcher.stop_token();
        let syzygy = std::env::var("SYZYGY_PATH")
            .ok()
            .filter(|p| !p.is_empty())
            .and_then(|p| match Syzygy::load(&p) {
                Ok(s) => Some(s),
                Err(e) => {
                    eprintln!("SyzygyPath env ignored: {e}");
                    None
                }
            });
        Self {
            board: Board::startpos(),
            history: Vec::new(),
            searcher: Some(searcher),
            pending: None,
            stop,
            hash_mb,
            threads: 1,
            network: None,
            syzygy,
            syzygy_dtz: true,
            policy,
            move_overhead_ms: 10,
        }
    }

    /// Waits for a running search to finish. If `stop_first` is true, requests
    /// a cooperative stop before waiting.
    fn wait_pending(&mut self, stop_first: bool) {
        if let Some(rx) = self.pending.take() {
            if stop_first {
                self.stop.store(true, Ordering::Relaxed);
            }
            if let Ok(searcher) = rx.recv() {
                self.searcher = Some(searcher);
            }
        }
    }

    fn poll_finished(&mut self) {
        let finished = if let Some(rx) = &self.pending {
            match rx.try_recv() {
                Ok(searcher) => Some(searcher),
                Err(mpsc::TryRecvError::Empty) => None,
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.pending = None;
                    None
                }
            }
        } else {
            None
        };
        if let Some(searcher) = finished {
            self.pending = None;
            self.searcher = Some(searcher);
        }
    }

    pub fn handle_line(&mut self, line: &str) -> bool {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            return true;
        }
        let mut parts = trimmed.split_whitespace();
        let command = parts.next().unwrap_or("");
        match command {
            "uci" => self.cmd_uci(),
            "isready" => {
                self.poll_finished();
                emit("readyok");
            }
            "ucinewgame" => {
                self.wait_pending(true);
                self.board = Board::startpos();
                self.history.clear();
                if let Some(s) = self.searcher.as_mut() {
                    s.clear_state();
                }
            }
            "position" => {
                self.wait_pending(true);
                self.cmd_position(trimmed);
            }
            "go" => {
                self.wait_pending(true);
                self.cmd_go(trimmed);
            }
            "stop" => {
                self.wait_pending(true);
            }
            "quit" => {
                self.wait_pending(true);
                return false;
            }
            "setoption" => {
                self.cmd_setoption(trimmed);
            }
            "debug" | "ponderhit" | "register" => {}
            _ => {}
        }
        true
    }

    fn cmd_uci(&mut self) {
        emit(&format!("id name {ENGINE_NAME}"));
        emit(&format!("id author {ENGINE_AUTHOR}"));
        emit("option name Hash type spin default 64 min 1 max 4096");
        emit("option name Threads type spin default 1 min 1 max 64");
        emit("option name EvalFile type string default");
        emit("option name SyzygyPath type string default");
        emit("option name SyzygyDtz type check default true");
        emit("option name PolicyFile type string default");
        emit("option name Move Overhead type spin default 10 min 0 max 5000");
        emit("uciok");
    }

    fn cmd_setoption(&mut self, line: &str) {
        let rest = line.trim_start_matches("setoption").trim();
        let tokens: Vec<&str> = rest.split_whitespace().collect();
        let mut name_parts: Vec<&str> = Vec::new();
        let mut value_parts: Vec<&str> = Vec::new();
        let mut in_value = false;
        let mut i = 0;
        while i < tokens.len() {
            let tok = tokens[i];
            if !in_value && tok == "name" {
                i += 1;
                continue;
            }
            if !in_value && tok == "value" {
                in_value = true;
                i += 1;
                continue;
            }
            if in_value {
                value_parts.push(tok);
            } else {
                name_parts.push(tok);
            }
            i += 1;
        }
        let name = name_parts.join(" ").to_lowercase();
        let value = value_parts.join(" ");
        match name.as_str() {
            "hash" => {
                if let Ok(mb) = value.parse::<usize>() {
                    let mb = mb.clamp(1, 4096);
                    self.hash_mb = mb;
                    if let Some(s) = self.searcher.as_mut() {
                        s.set_hash(mb);
                    }
                }
            }
            "threads" => {
                if let Ok(t) = value.parse::<usize>() {
                    self.threads = t.clamp(1, 64);
                }
            }
            "evalfile" => {
                let net = if value.is_empty() {
                    None
                } else {
                    match Network::from_file(&value) {
                        Ok(n) => Some(n),
                        Err(e) => {
                            emit(&format!("info string EvalFile error: {e}; using handcrafted PST eval"));
                            None
                        }
                    }
                };
                self.network = net.clone();
                if let Some(s) = self.searcher.as_mut() {
                    s.set_network(net);
                }
            }
            "syzygypath" => {
                let syzygy = if value.is_empty() || value == "<empty>" {
                    None
                } else {
                    match Syzygy::load(&value) {
                        Ok(s) => Some(s),
                        Err(e) => {
                            emit(&format!("info string SyzygyPath error: {e}"));
                            None
                        }
                    }
                };
                self.syzygy = syzygy;
                if let Some(s) = self.searcher.as_mut() {
                    s.set_syzygy(self.syzygy.clone());
                }
            }
            "syzygydtz" => {
                let on = value == "true" || value == "1";
                self.syzygy_dtz = on;
                if let Some(s) = self.searcher.as_mut() {
                    s.use_dtz = on;
                }
            }
            "policyfile" => {
                let policy = if value.is_empty() || value == "<empty>" {
                    None
                } else {
                    match Policy::load(&value) {
                        Ok(p) => Some(p),
                        Err(e) => {
                            emit(&format!("info string PolicyFile error: {e}"));
                            None
                        }
                    }
                };
                self.policy = policy;
                if let Some(s) = self.searcher.as_mut() {
                    s.set_policy(self.policy.clone());
                }
            }
            "move overhead" => {
                if let Ok(ms) = value.parse::<u64>() {
                    self.move_overhead_ms = ms.min(5000);
                }
            }
            _ => {}
        }
    }

    fn cmd_position(&mut self, line: &str) {
        let tokens: Vec<&str> = line.split_whitespace().collect();
        // tokens[0] == "position"
        let mut idx = 1;
        if idx >= tokens.len() {
            return;
        }
        let mut board;
        if tokens[idx] == "startpos" {
            board = Board::startpos();
            idx += 1;
        } else if tokens[idx] == "fen" {
            idx += 1;
            let start = idx;
            while idx < tokens.len() && tokens[idx] != "moves" && idx - start < 6 {
                idx += 1;
            }
            let fen = tokens[start..idx].join(" ");
            match fen.parse::<Board>() {
                Ok(b) => board = b,
                Err(_) => {
                    emit(&format!("info string invalid FEN: {fen}"));
                    return;
                }
            }
        } else {
            return;
        }

        let mut history = Vec::new();
        if idx < tokens.len() && tokens[idx] == "moves" {
            idx += 1;
            for tok in &tokens[idx..] {
                match parse_uci_move(&board, tok) {
                    Ok(mv) => {
                        history.push(board.hash());
                        board.play_unchecked(mv);
                    }
                    Err(_) => {
                        emit(&format!("info string invalid move: {tok}"));
                        break;
                    }
                }
            }
        }
        self.board = board;
        self.history = history;
    }

    fn cmd_go(&mut self, line: &str) {
        let tokens: Vec<&str> = line.split_whitespace().collect();
        let mut limits = SearchLimits::default();
        let mut any_limit = false;
        let mut i = 1;
        while i < tokens.len() {
            let tok = tokens[i];
            let next_val = |i: &mut usize| -> Option<u64> {
                *i += 1;
                tokens.get(*i).and_then(|s| s.parse::<u64>().ok())
            };
            match tok {
                "depth" => {
                    if let Some(v) = next_val(&mut i) {
                        limits.depth = Some(v.clamp(1, 64) as u8);
                        any_limit = true;
                    }
                }
                "nodes" => {
                    if let Some(v) = next_val(&mut i) {
                        limits.nodes = Some(v.max(1));
                        any_limit = true;
                    }
                }
                "movetime" => {
                    if let Some(v) = next_val(&mut i) {
                        limits.movetime = Some(v.max(1));
                        any_limit = true;
                    }
                }
                "wtime" => {
                    if let Some(v) = next_val(&mut i) {
                        limits.wtime = Some(v);
                        any_limit = true;
                    }
                }
                "btime" => {
                    if let Some(v) = next_val(&mut i) {
                        limits.btime = Some(v);
                        any_limit = true;
                    }
                }
                "winc" => {
                    if let Some(v) = next_val(&mut i) {
                        limits.winc = Some(v);
                        any_limit = true;
                    }
                }
                "binc" => {
                    if let Some(v) = next_val(&mut i) {
                        limits.binc = Some(v);
                        any_limit = true;
                    }
                }
                "movestogo" => {
                    if let Some(v) = next_val(&mut i) {
                        limits.movestogo = Some(v.clamp(1, u32::MAX as u64) as u32);
                        any_limit = true;
                    }
                }
                "infinite" => {
                    limits.infinite = true;
                    any_limit = true;
                }
                _ => {}
            }
            i += 1;
        }
        if !any_limit {
            limits.infinite = true;
        }
        limits.move_overhead = self.move_overhead_ms;
        if limits.depth.is_none() {
            // Always search iteratively until a time/node/stop limit triggers.
            limits.depth = Some(64);
        }

        let mut searcher = self.searcher.take().unwrap_or_else(|| {
            let mut s = Searcher::new(self.hash_mb);
            s.set_network(self.network.clone());
            s
        });
        searcher.set_network(self.network.clone());
        searcher.set_syzygy(self.syzygy.clone());
        searcher.set_policy(self.policy.clone());
        searcher.use_dtz = self.syzygy_dtz;
        searcher.print_info = true;
        searcher.reset_stop();

        let board = self.board.clone();
        let history = self.history.clone();
        let (tx, rx) = mpsc::channel::<Searcher>();
        self.pending = Some(rx);

        thread::spawn(move || {
            let result = searcher.search(&board, &history, &limits);
            let best = result.best_move.unwrap_or(cozy_chess::Move {
                from: cozy_chess::Square::A1,
                to: cozy_chess::Square::A1,
                promotion: None,
            });
            // UCI "0000" for no legal move.
            let has_move = best.from != best.to;
            if has_move {
                let text = format!("{}", display_uci_move(&board, best));
                emit(&format!("bestmove {text}"));
            } else {
                emit("bestmove 0000");
            }
            let _ = tx.send(searcher);
        });
    }

    pub fn run(&mut self) {
        let stdin = io::stdin();
        let mut reader = io::BufReader::new(stdin.lock());
        let mut line = String::new();
        loop {
            line.clear();
            match reader.read_line(&mut line) {
                Ok(0) => {
                    self.wait_pending(true);
                    break;
                }
                Ok(_) => {
                    if !self.handle_line(&line) {
                        break;
                    }
                }
                Err(_) => break,
            }
        }
    }
}

impl Default for UciEngine {
    fn default() -> Self {
        Self::new()
    }
}

/// Simple benchmark harness for recording NPS (`engine bench [depth]`).
pub fn run_bench(args: &[String]) {
    let depth: u8 = args
        .get(0)
        .and_then(|s| s.parse::<u8>().ok())
        .unwrap_or(12)
        .clamp(1, 64);
    let hash_mb: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(64);
    let fens = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    ];
    let mut searcher = Searcher::new(hash_mb);
    if let Ok(path) = std::env::var("POLICY_FILE") {
        if !path.is_empty() {
            match Policy::load(&path) {
                Ok(p) => searcher.set_policy(Some(p)),
                Err(e) => eprintln!("PolicyFile error: {e}"),
            }
        }
    }
    if let Ok(path) = std::env::var("SYZYGY_PATH") {
        if !path.is_empty() {
            match Syzygy::load(&path) {
                Ok(s) => searcher.set_syzygy(Some(s)),
                Err(e) => eprintln!("SyzygyPath error: {e}"),
            }
        }
    }
    if let Ok(path) = std::env::var("EVALFILE") {
        if !path.is_empty() {
            match Network::from_file(&path) {
                Ok(net) => searcher.set_network(Some(net)),
                Err(e) => eprintln!("EvalFile error: {e}"),
            }
        }
    }
    let mut total_nodes = 0u64;
    let mut total_ms = 0u64;
    for fen in fens {
        let board: Board = fen.parse().unwrap();
        searcher.reset_stop();
        let limits = SearchLimits { depth: Some(depth), ..Default::default() };
        let res = searcher.search(&board, &[], &limits);
        let nps = if res.time_ms > 0 { res.nodes * 1000 / res.time_ms } else { 0 };
        println!(
            "bench fen={fen} depth={} score={} nodes={} time={}ms nps={} bestmove={}",
            res.depth,
            res.score,
            res.nodes,
            res.time_ms,
            nps,
            res.best_move
                .map(|m| format!("{}", display_uci_move(&board, m)))
                .unwrap_or_else(|| "none".to_string())
        );
        total_nodes += res.nodes;
        total_ms += res.time_ms.max(1);
    }
    println!(
        "bench total depth={depth} nodes={total_nodes} time={total_ms}ms nps={}",
        total_nodes * 1000 / total_ms.max(1)
    );
}
