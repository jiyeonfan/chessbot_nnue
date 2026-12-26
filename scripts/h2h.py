#!/usr/bin/env python3
"""Head-to-head match runner: local chessbot vs a Stockfish binary.

Reads a YAML configuration (default: h2h.yaml), runs one fastchess match per
Stockfish Elo band using UCI_LimitStrength/UCI_Elo, parses the PGNs, and writes
a Markdown + JSON summary with score and implied chessbot Elo per band.

Invoked via ../h2h.sh; can also be run directly with python3.
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import json
import math
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

try:
    import yaml
except ImportError:  # pragma: no cover - environment check
    print(
        "h2h: Python package PyYAML is required (e.g. `pip install pyyaml` "
        "or `sudo apt-get install python3-yaml`).",
        file=sys.stderr,
    )
    sys.exit(2)


DEFAULTS = {
    "local": {
        "cmd": "target/release/engine",
        "name": "chessbot",
        "eval_file": "nets/incumbent.bin",
        "options": {"Hash": 32, "Threads": 1},
    },
    "stockfish": {
        "path": "third_party/stockfish/stockfish",
        "name": "stockfish",
        "options": {"Threads": 1, "Hash": 32},
    },
    "match": {
        "nodes": 5000,
        "tc": "10+0.1",
        "book": "data/book.epd",
        "book_format": "epd",
        "book_order": "random",
        "concurrency": 6,
        "max_moves": 300,
        "seed": 5000,
        "seed_step": 1000,
        "fastchess": "./fastchess",
        "recover": True,
    },
    "ladder": {
        "games_per_band": 100,
        "bands": [
            {"elo": 1320},
            {"elo": 1500},
            {"elo": 1800},
            {"elo": 2100},
            {"elo": 2400},
        ],
    },
    "output_dir": "logs/h2h",
}


class ConfigError(Exception):
    pass


def deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge dicts; non-dict values in override win."""
    out = copy.deepcopy(base)
    for key, val in (override or {}).items():
        if isinstance(val, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], val)
        else:
            out[key] = copy.deepcopy(val)
    return out


def load_config(path: Path) -> dict:
    if not path.is_file():
        raise ConfigError(f"config file not found: {path}")
    try:
        with path.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"failed to parse YAML {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"top-level YAML in {path} must be a mapping")
    return deep_merge(DEFAULTS, raw)


def resolve_path(root: Path, value: str | None) -> Path | None:
    if value is None or str(value).strip() == "":
        return None
    p = Path(os.path.expanduser(str(value)))
    if not p.is_absolute():
        p = root / p
    return p.resolve()


def require_executable(path: Path, label: str, hint: str = "") -> None:
    if not path.is_file():
        msg = f"{label} not found: {path}"
        if hint:
            msg += f"\n  hint: {hint}"
        raise ConfigError(msg)
    if not os.access(path, os.X_OK):
        raise ConfigError(f"{label} is not executable: {path}")


def option_value(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def option_tokens(options: dict) -> list[str]:
    tokens = []
    for key, value in (options or {}).items():
        if value is None:
            continue
        tokens.append(f"option.{key}={option_value(value)}")
    return tokens


def positive_int(value, label: str, minimum: int = 1) -> int:
    try:
        iv = int(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{label} must be an integer, got {value!r}") from exc
    if isinstance(value, bool) or iv < minimum:
        raise ConfigError(f"{label} must be an integer >= {minimum}, got {value!r}")
    return iv


def validate_and_resolve(cfg: dict, root: Path) -> dict:
    # ---- local engine ------------------------------------------------------
    local = cfg.get("local") or {}
    if not isinstance(local, dict):
        raise ConfigError("local must be a mapping")
    local_cmd = resolve_path(root, local.get("cmd"))
    if local_cmd is None:
        raise ConfigError("local.cmd must be set")
    require_executable(
        local_cmd,
        "local engine",
        "build it with `cargo build --release --workspace`",
    )
    local_name = str(local.get("name") or "chessbot")
    eval_file = resolve_path(root, local.get("eval_file"))
    eval_available = eval_file is not None and eval_file.is_file()
    if eval_file is not None and not eval_available:
        print(
            f"h2h: warning: local.eval_file not found ({eval_file}); "
            "running without EvalFile (PST fallback)",
            file=sys.stderr,
        )
    local_options = local.get("options") or {}
    if not isinstance(local_options, dict):
        raise ConfigError("local.options must be a mapping")

    # ---- Stockfish ---------------------------------------------------------
    sf = cfg.get("stockfish") or {}
    if not isinstance(sf, dict):
        raise ConfigError("stockfish must be a mapping")
    env_sf = os.environ.get("STOCKFISH_BIN", "").strip()
    sf_path = resolve_path(root, env_sf or sf.get("path"))
    if sf_path is None:
        raise ConfigError("stockfish.path must be set (or set STOCKFISH_BIN)")
    require_executable(
        sf_path,
        "Stockfish binary",
        "run `scripts/fetch_stockfish.sh` or set stockfish.path in the config",
    )
    sf_name = str(sf.get("name") or "stockfish")
    sf_options = sf.get("options") or {}
    if not isinstance(sf_options, dict):
        raise ConfigError("stockfish.options must be a mapping")

    # ---- fastchess / match settings ---------------------------------------
    match = cfg.get("match") or {}
    if not isinstance(match, dict):
        raise ConfigError("match must be a mapping")
    fastchess = resolve_path(root, match.get("fastchess") or "./fastchess")
    require_executable(
        fastchess,
        "fastchess binary",
        "run `scripts/build_fastchess_book.sh` or build fastchess",
    )
    book = resolve_path(root, match.get("book"))
    if book is None or not book.is_file():
        raise ConfigError(
            f"opening book not found: {book or match.get('book')!r}\n"
            "  hint: run `scripts/build_fastchess_book.sh`"
        )
    book_format = str(match.get("book_format", "epd")).lower()
    if book_format not in ("epd", "pgn"):
        raise ConfigError("match.book_format must be 'epd' or 'pgn'")
    book_order = str(match.get("book_order", "random")).lower()
    if book_order not in ("random", "sequential"):
        raise ConfigError("match.book_order must be 'random' or 'sequential'")

    tc = match.get("tc")
    if tc is not None:
        tc = str(tc).strip() or None
    nodes = match.get("nodes")
    if nodes is not None:
        nodes = positive_int(nodes, "match.nodes")
    if tc is None and nodes is None:
        raise ConfigError("at least one of match.tc or match.nodes must be set")

    concurrency = positive_int(match.get("concurrency", 1), "match.concurrency")
    max_moves = positive_int(match.get("max_moves", 300), "match.max_moves")
    seed = int(match.get("seed", 5000))
    seed_step = int(match.get("seed_step", 1000))
    recover = bool(match.get("recover", True))

    # ---- ladder ------------------------------------------------------------
    ladder = cfg.get("ladder") or {}
    if not isinstance(ladder, dict):
        raise ConfigError("ladder must be a mapping")
    default_games = positive_int(
        ladder.get("games_per_band", 100), "ladder.games_per_band", minimum=2
    )
    if default_games % 2 != 0:
        raise ConfigError(
            "ladder.games_per_band must be even (games are played in "
            "colour-reversed pairs, 2 games per round)"
        )
    raw_bands = ladder.get("bands")
    if not isinstance(raw_bands, list) or not raw_bands:
        raise ConfigError("ladder.bands must be a non-empty list")

    bands = []
    seen_elos = set()
    for idx, raw in enumerate(raw_bands):
        if not isinstance(raw, dict):
            raise ConfigError(f"ladder.bands[{idx}] must be a mapping")
        if "elo" not in raw:
            raise ConfigError(f"ladder.bands[{idx}] is missing 'elo'")
        elo = positive_int(raw["elo"], f"ladder.bands[{idx}].elo")
        if elo in seen_elos:
            raise ConfigError(f"duplicate ladder band elo: {elo}")
        seen_elos.add(elo)
        games = positive_int(
            raw.get("games", default_games), f"ladder.bands[{idx}].games", minimum=2
        )
        if games % 2 != 0:
            raise ConfigError(
                f"ladder.bands[{idx}].games must be even (got {games}); "
                "fastchess plays colour-reversed pairs"
            )
        band_nodes = raw.get("nodes", nodes)
        if band_nodes is not None:
            band_nodes = positive_int(band_nodes, f"ladder.bands[{idx}].nodes")
        band_tc = raw.get("tc", tc)
        if band_tc is not None:
            band_tc = str(band_tc).strip() or None
        if band_tc is None and band_nodes is None:
            raise ConfigError(
                f"ladder.bands[{idx}] has neither tc nor nodes (and match has neither)"
            )
        band_seed = int(raw.get("seed", seed + idx * seed_step))
        extra_sf = raw.get("stockfish_options") or {}
        if not isinstance(extra_sf, dict):
            raise ConfigError(f"ladder.bands[{idx}].stockfish_options must be a mapping")
        if elo < 1320 or elo > 3190:
            print(
                f"h2h: warning: elo {elo} is outside Stockfish 19's "
                "UCI_Elo range 1320..3190",
                file=sys.stderr,
            )
        bands.append(
            {
                "elo": elo,
                "games": games,
                "nodes": band_nodes,
                "tc": band_tc,
                "seed": band_seed,
                "stockfish_options": extra_sf,
            }
        )

    output_dir = resolve_path(root, cfg.get("output_dir") or "logs/h2h")
    assert output_dir is not None

    return {
        "local": {
            "cmd": local_cmd,
            "name": local_name,
            "eval_file": eval_file if eval_available else None,
            "options": local_options,
        },
        "stockfish": {
            "path": sf_path,
            "name": sf_name,
            "options": sf_options,
        },
        "match": {
            "fastchess": fastchess,
            "book": book,
            "book_format": book_format,
            "book_order": book_order,
            "concurrency": concurrency,
            "max_moves": max_moves,
            "seed": seed,
            "recover": recover,
            "nodes": nodes,
            "tc": tc,
        },
        "bands": bands,
        "output_dir": output_dir,
    }


def build_band_command(cfg: dict, band: dict, run_dir: Path) -> tuple[list[str], dict]:
    local = cfg["local"]
    sf = cfg["stockfish"]
    match = cfg["match"]
    elo = band["elo"]

    local_opts = dict(local["options"])
    if local["eval_file"] is not None:
        local_opts["EvalFile"] = str(local["eval_file"])

    sf_opts = dict(sf["options"])
    sf_opts.update(band.get("stockfish_options") or {})
    sf_opts["UCI_LimitStrength"] = True
    sf_opts["UCI_Elo"] = elo

    cmd = [str(match["fastchess"])]
    cmd += ["-engine", f"cmd={local['cmd']}", f"name={local['name']}"]
    cmd += option_tokens(local_opts)
    cmd += ["-engine", f"cmd={sf['path']}", f"name={sf['name']}"]
    cmd += option_tokens(sf_opts)

    cmd += ["-each", "proto=uci"]
    if band.get("tc") is not None:
        cmd += [f"tc={band['tc']}"]
    if band.get("nodes") is not None:
        cmd += [f"nodes={band['nodes']}"]

    pgn_path = run_dir / f"elo-{elo}.pgn"
    log_path = run_dir / f"elo-{elo}.log"
    cmd += [
        "-rounds",
        str(band["games"] // 2),
        "-games",
        "2",
        "-concurrency",
        str(match["concurrency"]),
        "-openings",
        f"file={match['book']}",
        f"format={match['book_format']}",
        f"order={match['book_order']}",
        "-srand",
        str(band["seed"]),
        "-maxmoves",
        str(match["max_moves"]),
    ]
    if match["recover"]:
        cmd.append("-recover")
    cmd += [
        "-pgnout",
        f"file={pgn_path}",
        "append=false",
        "-event",
        f"chessbot h2h vs Stockfish UCI_Elo={elo}",
    ]
    return cmd, {"pgn": pgn_path, "log": log_path}


TAG_RE = re.compile(r'^\[(\w+)\s+"(.*)"\]\s*$')


def parse_pgn(pgn_path: Path, local_name: str, sf_name: str) -> dict:
    """Count wins/draws/losses for the local engine from a fastchess PGN."""
    games = []
    current: dict[str, str] = {}
    if not pgn_path.is_file():
        return {"games": 0, "wins": 0, "draws": 0, "losses": 0, "unknown": 0}
    with pgn_path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            stripped = line.strip()
            if stripped.startswith("[Event "):
                if current.get("Result"):
                    games.append(current)
                current = {}
                continue
            m = TAG_RE.match(stripped)
            if m and m.group(1) in ("White", "Black", "Result"):
                current[m.group(1)] = m.group(2)
    if current.get("Result"):
        games.append(current)

    wins = draws = losses = unknown = 0
    flip = {"1-0": "0-1", "0-1": "1-0", "1/2-1/2": "1/2-1/2"}
    for g in games:
        white = g.get("White", "")
        black = g.get("Black", "")
        result = g.get("Result", "*")
        if white == local_name and black == sf_name:
            local_result = result
        elif black == local_name and white == sf_name:
            local_result = flip.get(result, "*")
        else:
            unknown += 1
            continue
        if local_result == "1-0":
            wins += 1
        elif local_result == "0-1":
            losses += 1
        elif local_result == "1/2-1/2":
            draws += 1
        else:
            unknown += 1
    return {
        "games": wins + draws + losses,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "unknown": unknown,
    }


def compute_band_stats(band: dict, result: dict) -> dict:
    w, d, l = result["wins"], result["draws"], result["losses"]
    n = result["games"]
    elo = band["elo"]
    if n == 0:
        score = None
        diff = None
        implied = None
        ci = None
    else:
        score = (w + 0.5 * d) / n
        if 0.0 < score < 1.0:
            diff = -400.0 * math.log10((1.0 - score) / score)
            implied = elo + diff
            # Standard error of the mean score (trinomial: 1 / 0.5 / 0).
            variance = (w * (1.0 - score) ** 2 + d * (0.5 - score) ** 2 + l * score**2) / n
            se = math.sqrt(variance / n) if n > 1 else 0.0
            ci = 1.96 * se * (400.0 / math.log(10.0)) / (score * (1.0 - score))
        else:
            diff = None
            implied = None
            ci = None
    return {
        "elo": elo,
        "games": n,
        "wins": w,
        "draws": d,
        "losses": l,
        "unknown": result["unknown"],
        "score": score,
        "elo_diff": diff,
        "elo_ci95": ci,
        "estimated_local_elo": implied,
    }


def fmt_float(value, digits: int = 1, signed: bool = False) -> str:
    if value is None:
        return "n/a"
    if abs(value) < 0.5 * 10 ** (-digits):
        value = 0.0
    if signed:
        return f"{value:+.{digits}f}"
    return f"{value:.{digits}f}"


def format_score(row: dict) -> str:
    if row["score"] is None:
        return "n/a"
    return f"{100.0 * row['score']:.2f}%"


def format_est(row: dict) -> str:
    if row["estimated_local_elo"] is None:
        return "n/a"
    if row["elo_ci95"] is None:
        return f"{row['estimated_local_elo']:.0f}"
    return f"{row['estimated_local_elo']:.0f} +/- {row['elo_ci95']:.0f}"


def print_table(rows: list[dict]) -> None:
    header = (
        f"{'SF Elo':>7}  {'Games':>5}  {'W-D-L':>13}  {'Score':>7}  "
        f"{'Elo diff':>13}  {'Est. chessbot Elo':>18}"
    )
    print()
    print(header)
    print("-" * len(header))
    for r in rows:
        wdl = f"{r['wins']}-{r['draws']}-{r['losses']}"
        print(
            f"{r['elo']:>7}  {r['games']:>5}  {wdl:>13}  {format_score(r):>7}  "
            f"{fmt_float(r['elo_diff'], signed=True):>13}  {format_est(r):>18}"
        )


def markdown_summary(meta: dict, rows: list[dict]) -> str:
    eval_label = f"`{meta['eval_file']}`" if meta["eval_file"] else "PST fallback"
    lines = [
        "# chessbot vs Stockfish — head-to-head",
        "",
        f"- Run: `{meta['run_id']}`",
        f"- Started: {meta['started_at']}",
        f"- Local engine: `{meta['local_cmd']}` (name `{meta['local_name']}`, "
        f"EvalFile: {eval_label})",
        f"- Stockfish: `{meta['stockfish_path']}` (sha256 `{meta['stockfish_sha256']}`)",
        f"- Match: nodes={meta['nodes']}, tc={meta['tc']}, book=`{meta['book']}` "
        f"({meta['book_format']}, {meta['book_order']}), concurrency={meta['concurrency']}, "
        f"max_moves={meta['max_moves']}",
        "",
        "| Stockfish Elo | Games | W-D-L | Score | Elo diff | Est. chessbot Elo |",
        "|---:|---:|---|---:|---:|---:|",
    ]
    for r in rows:
        wdl = f"{r['wins']}-{r['draws']}-{r['losses']}"
        lines.append(
            f"| {r['elo']} | {r['games']} | {wdl} | {format_score(r)} | "
            f"{fmt_float(r['elo_diff'], signed=True)} | {format_est(r)} |"
        )
    total = {
        "games": sum(r["games"] for r in rows),
        "wins": sum(r["wins"] for r in rows),
        "draws": sum(r["draws"] for r in rows),
        "losses": sum(r["losses"] for r in rows),
    }
    lines += [
        "",
        f"**Total:** {total['games']} games, "
        f"{total['wins']} wins / {total['draws']} draws / {total['losses']} losses.",
        "",
        "`Est. chessbot Elo` = Stockfish UCI_Elo + Elo difference implied by the "
        "local score (95% CI from the score standard error; `n/a` if the score is 0% or 100%).",
        "",
        f"Artifacts: `{meta['run_dir']}` (per-band `.log` and `.pgn`, `summary.json`, `summary.md`).",
        "",
    ]
    return "\n".join(lines)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def tail_text(path: Path, lines: int = 30) -> str:
    try:
        with path.open("r", encoding="utf-8", errors="replace") as f:
            content = f.readlines()
        return "".join(content[-lines:])
    except OSError:
        return ""


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="h2h.sh",
        description="Run head-to-head matches between the local chessbot engine and "
        "Stockfish across an Elo ladder configured in YAML.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  ./h2h.sh                          # use h2h.yaml\n"
            "  ./h2h.sh h2h.yaml                 # explicit config\n"
            "  ./h2h.sh --dry-run                # print planned fastchess commands\n"
            "  ./h2h.sh --elo 1500,1800          # run only selected bands\n"
            "  STOCKFISH_BIN=/path/to/sf ./h2h.sh\n"
        ),
    )
    parser.add_argument("config", nargs="?", help="YAML config path (default: h2h.yaml)")
    parser.add_argument("--config", dest="config_opt", help="YAML config path")
    parser.add_argument(
        "--dry-run", action="store_true", help="validate config and print commands only"
    )
    parser.add_argument(
        "--elo",
        help="comma-separated subset of ladder Elo bands to run (e.g. 1500,1800)",
    )
    parser.add_argument(
        "--out-dir",
        help="override output directory (default from config: logs/h2h)",
    )
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    root = Path(
        os.environ.get("H2H_ROOT")
        or Path(__file__).resolve().parent.parent
    ).resolve()
    config_path = args.config_opt or args.config or os.environ.get("H2H_CONFIG") or "h2h.yaml"
    cfg_path = resolve_path(root, config_path)
    assert cfg_path is not None

    try:
        raw_cfg = load_config(cfg_path)
        if args.out_dir:
            raw_cfg["output_dir"] = args.out_dir
        cfg = validate_and_resolve(raw_cfg, root)
    except ConfigError as exc:
        print(f"h2h: error: {exc}", file=sys.stderr)
        return 2

    bands = cfg["bands"]
    if args.elo:
        try:
            wanted = {int(x.strip()) for x in args.elo.split(",") if x.strip()}
        except ValueError:
            print(f"h2h: error: invalid --elo value: {args.elo!r}", file=sys.stderr)
            return 2
        bands = [b for b in bands if b["elo"] in wanted]
        missing = wanted - {b["elo"] for b in bands}
        if missing:
            print(
                f"h2h: error: band(s) not in config ladder: "
                f"{', '.join(str(x) for x in sorted(missing))}",
                file=sys.stderr,
            )
            return 2

    timestamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = cfg["output_dir"] / timestamp
    if args.dry_run:
        print(f"h2h config: {cfg_path}")
        print(f"h2h run dir (would be): {run_dir}")
        for band in bands:
            cmd, paths = build_band_command(cfg, band, run_dir)
            print(f"\n# elo={band['elo']} games={band['games']} seed={band['seed']}")
            print(shlex.join(cmd))
        return 0

    run_dir.mkdir(parents=True, exist_ok=True)
    started_at = dt.datetime.now().isoformat(timespec="seconds")
    meta_base = {
        "run_id": timestamp,
        "started_at": started_at,
        "run_dir": str(run_dir),
        "config": str(cfg_path),
        "local_cmd": str(cfg["local"]["cmd"]),
        "local_name": cfg["local"]["name"],
        "eval_file": str(cfg["local"]["eval_file"]) if cfg["local"]["eval_file"] else None,
        "stockfish_path": str(cfg["stockfish"]["path"]),
        "stockfish_sha256": sha256_file(cfg["stockfish"]["path"]),
        "book": str(cfg["match"]["book"]),
        "book_format": cfg["match"]["book_format"],
        "book_order": cfg["match"]["book_order"],
        "concurrency": cfg["match"]["concurrency"],
        "max_moves": cfg["match"]["max_moves"],
        "nodes": cfg["match"]["nodes"],
        "tc": cfg["match"]["tc"],
    }
    print(f"h2h: config={cfg_path}")
    print(f"h2h: local={cfg['local']['cmd']} eval={cfg['local']['eval_file'] or 'PST'}")
    print(f"h2h: stockfish={cfg['stockfish']['path']}")
    print(f"h2h: output={run_dir}")

    rows = []
    failures = []
    for band in bands:
        elo = band["elo"]
        cmd, paths = build_band_command(cfg, band, run_dir)
        print(
            f"h2h: running elo={elo} games={band['games']} "
            f"nodes={band['nodes']} tc={band['tc']} seed={band['seed']}",
            flush=True,
        )
        started = time.time()
        with paths["log"].open("w", encoding="utf-8") as logf:
            logf.write("# command: " + shlex.join(cmd) + "\n")
            logf.flush()
            proc = subprocess.run(cmd, cwd=run_dir, stdout=logf, stderr=subprocess.STDOUT)
        elapsed = time.time() - started
        if proc.returncode != 0:
            msg = (
                f"fastchess failed for elo={elo} (exit {proc.returncode}); "
                f"log: {paths['log']}"
            )
            print(f"h2h: error: {msg}", file=sys.stderr)
            tail = tail_text(paths["log"])
            if tail:
                print(tail, file=sys.stderr)
            failures.append(msg)
            break
        result = parse_pgn(paths["pgn"], cfg["local"]["name"], cfg["stockfish"]["name"])
        if result["games"] != band["games"]:
            print(
                f"h2h: warning: elo={elo}: expected {band['games']} games, "
                f"parsed {result['games']} from {paths['pgn']} "
                f"(unknown={result['unknown']})",
                file=sys.stderr,
            )
        if result["games"] == 0:
            msg = f"no games parsed for elo={elo}; see {paths['log']}"
            print(f"h2h: error: {msg}", file=sys.stderr)
            failures.append(msg)
            break
        row = compute_band_stats(band, result)
        row["elapsed_s"] = round(elapsed, 2)
        row["log"] = str(paths["log"])
        row["pgn"] = str(paths["pgn"])
        rows.append(row)
        print(
            f"h2h: elo={elo} done in {elapsed:.1f}s: "
            f"{row['wins']}W/{row['draws']}D/{row['losses']}L "
            f"score={format_score(row)} elo_diff={fmt_float(row['elo_diff'], signed=True)} "
            f"est_elo={format_est(row)}",
            flush=True,
        )

    finished_at = dt.datetime.now().isoformat(timespec="seconds")
    meta = dict(meta_base)
    meta["finished_at"] = finished_at
    meta["rows"] = rows
    meta["failures"] = failures

    print_table(rows)
    if rows:
        md = markdown_summary(meta, rows)
        (run_dir / "summary.md").write_text(md, encoding="utf-8")
        (run_dir / "summary.json").write_text(
            json.dumps(meta, indent=2) + "\n", encoding="utf-8"
        )
        print(f"\nh2h: summary written to {run_dir / 'summary.md'} and summary.json")

    if failures:
        print(f"h2h: aborted with {len(failures)} failure(s)", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
