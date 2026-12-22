use engine::uci::{run_bench, UciEngine};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(|s| s.as_str()) == Some("bench") {
        run_bench(&args[1..]);
        return;
    }
    let mut uci = UciEngine::new();
    uci.run();
}
