//! Debugging helper: evaluate FENs with an optional quantized NNUE network.
//! Usage: cargo run --release -p engine --example eval -- <net.bin|-> <FEN> [FEN...]

use engine::cozy_chess::Board;
use engine::nnue::{reference_eval, Network};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 2 {
        eprintln!("usage: eval <net.bin|-> <FEN> [FEN...]");
        std::process::exit(2);
    }
    let net = if args[0] == "-" {
        None
    } else {
        Some(Network::from_file(&args[0]).expect("load network"))
    };
    for fen in &args[1..] {
        let board: Board = fen.parse().expect("valid FEN");
        let stm = board.side_to_move();
        let eval = match &net {
            Some(n) => reference_eval(n, &board),
            None => engine::eval::evaluate(&board),
        };
        println!("stm={:?} eval={} fen={}", stm, eval, fen);
    }
}
