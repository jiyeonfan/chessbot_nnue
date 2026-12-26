# Head-to-head harness (chessbot vs Stockfish)

`h2h.sh` runs the local engine against a Stockfish binary across a configurable
Elo ladder using `fastchess`. It is meant for strength tracking/calibration,
separate from the self-play gating loop in `harness.sh`.

## Plan / design

1. **Config-first YAML** (`h2h.yaml`): local engine, Stockfish binary, match
   limits, opening book, concurrency, and a ladder of Stockfish `UCI_Elo`
   bands with per-band game counts.
2. **One fastchess match per band**: Stockfish is configured with
   `UCI_LimitStrength=true` and `UCI_Elo=<band elo>`; both engines receive the
   same node/time limit and random colour-reversed opening pairs.
3. **PGN parsing + rating estimate**: from each band's PGN, count W/D/L for
   chessbot, compute score and implied Elo difference
   (`-400 * log10((1-score)/score)`), and report an estimated chessbot Elo
   (`band elo + diff`) with a 95% CI from the score standard error.
4. **Artifacts**: per-run directory under `logs/h2h/<timestamp>/` containing
   per-band `.log`/`.pgn` files plus `summary.md` and `summary.json`.
5. **Smoke/dry-run support**: `--dry-run` prints the exact fastchess commands;
   `--elo` selects a subset of bands for quick tests.

## Prerequisites

- `fastchess` at `./fastchess` (see `scripts/build_fastchess_book.sh`).
- Opening book `data/book.epd`.
- Built engine `target/release/engine` and (optionally) `nets/incumbent.bin`
  (currently the gen-58 H=256 incumbent).
- Optional Syzygy 3-4-5 tables in `third_party/syzygy/` and the learned
  move-ordering policy `nets/policy.bin`. `h2h.sh` auto-exports them as
  `SYZYGY_PATH` / `POLICY_FILE` for the local engine (same defaults as
  `harness.sh`; override the env vars or set `H2H_POLICY=0` to disable the
  policy). DTZ scoring is on by default (`SyzygyDtz: true` in `h2h.yaml`).
- Python 3 with PyYAML (`python3 -c "import yaml"`).
- A Stockfish binary. Fetch the official prebuilt Linux x86-64 release with:

```bash
scripts/fetch_stockfish.sh
# installs third_party/stockfish/stockfish (Stockfish 19 by default)
```

Or point `stockfish.path` in `h2h.yaml` at any Stockfish binary, or set
`STOCKFISH_BIN=/path/to/stockfish`.

## Usage

```bash
# Run the full ladder in h2h.yaml
./h2h.sh

# Use a specific config file
./h2h.sh configs/my_ladder.yaml

# Print planned fastchess commands without playing
./h2h.sh --dry-run

# Run only selected Elo bands (comma-separated)
./h2h.sh --elo 1500,1800

# Override output directory
./h2h.sh --out-dir logs/h2h-check
```

`h2h.sh` changes to the repository root, verifies `python3`/PyYAML, and runs
`scripts/h2h.py`. Relative paths in the YAML are resolved from the repo root.

## Config reference (`h2h.yaml`)

```yaml
local:
  cmd: target/release/engine
  name: chessbot
  eval_file: nets/incumbent.bin   # null -> PST fallback
  options:
    Hash: 32
    Threads: 1

stockfish:
  path: third_party/stockfish/stockfish
  name: stockfish
  options:
    Threads: 1
    Hash: 32

match:
  nodes: 5000          # set null to use only tc
  tc: "10+0.1"         # set null to use only nodes
  book: data/book.epd
  book_format: epd
  book_order: random
  concurrency: 6
  max_moves: 300
  seed: 5000           # band seed = seed + band_index * seed_step
  seed_step: 1000
  fastchess: ./fastchess
  recover: true

ladder:
  games_per_band: 100  # must be even (fastchess plays colour-reversed pairs)
  bands:
    - elo: 1320
    - elo: 1500
    - elo: 1800
      games: 200       # optional per-band override
      nodes: 10000     # optional per-band limit override
      tc: "10+0.1"
      seed: 1234
      stockfish_options: {}
    - elo: 2100
    - elo: 2400

output_dir: logs/h2h
```

Notes:

- `elo` is passed to Stockfish as `UCI_Elo` with `UCI_LimitStrength=true`
  (Stockfish 19 supports 1320–3190; values outside this range trigger a warning).
- `games` must be even because fastchess plays each opening with swapped colours
  (`-rounds games/2 -games 2`).
- Per-band `stockfish_options` are merged over `stockfish.options` and the
  ladder's `UCI_LimitStrength`/`UCI_Elo` options.
- Local `options` and Stockfish `options` are passed as `option.<Name>=<Value>`;
  booleans are formatted as lowercase `true`/`false`.
- If `local.eval_file` is missing, the script warns and runs without
  `EvalFile` (handcrafted PST fallback).

## Output

Per-run directory: `<output_dir>/<YYYYMMDD-HHMMSS>/`

- `elo-<N>.log` — fastchess stdout/stderr (including game results and final
  summary; first line records the exact command).
- `elo-<N>.pgn` — games for that band.
- `summary.json` — machine-readable results, metadata, binary/net hashes,
  config summary, and per-band log/PGN paths.
- `summary.md` — human-readable table.
- `config.json` — fastchess's auto-saved config from the last band (fastchess
  is run with its cwd set to the run directory so this does not pollute the
  repo root; each band's exact command is also recorded on line 1 of its log).

Terminal output is a table like:

```text
 SF Elo  Games  W-D-L          Score    Elo diff   Est. chessbot Elo
---------------------------------------------------------------------
   1320    100  55-20-25      65.00%      +108.2    1428 +/- 110
   ...
```

`Est. chessbot Elo` is the Stockfish band Elo plus the Elo difference implied
by chessbot's score in that band; it is `n/a` if chessbot scored 0% or 100%
(no finite Elo estimate). The 95% CI comes from the standard error of the mean
score using the trinomial W/D/L outcomes.

## Smoke test

A quick end-to-end check (few games, low nodes) can be run with:

```bash
python3 - <<'PY'
import yaml
cfg = yaml.safe_load(open("h2h.yaml"))
cfg["ladder"]["bands"] = [{"elo": 1320, "games": 4}, {"elo": 1800, "games": 4}]
cfg["match"]["nodes"] = 1000
cfg["match"]["concurrency"] = 2
yaml.safe_dump(cfg, open("/tmp/h2h_smoke.yaml", "w"), sort_keys=False)
PY
./h2h.sh /tmp/h2h_smoke.yaml
```

## Troubleshooting

- **Stockfish not found**: run `scripts/fetch_stockfish.sh` or set
  `STOCKFISH_BIN` / `stockfish.path`.
- **`fastchess` failures**: check `elo-<N>.log`; the script prints the tail of
  the log and aborts on a non-zero fastchess exit.
- **Game count mismatch**: the script warns if the number of parsed PGN games
  differs from the configured `games` (unknown PGN tags or aborted games are
  counted separately).
- **Too slow / too fast**: adjust `match.nodes` / `match.tc` and
  `match.concurrency`; per-band overrides are supported.
