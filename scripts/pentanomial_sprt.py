#!/usr/bin/env python3
"""Pentanomial (paired-game) Elo estimate and SPRT LLR from a fastchess PGN.

Colour-reversed pairs share the same Round and opening FEN. Each pair's
candidate score is in {0, 0.25, 0.5, 0.75, 1.0}; using pair scores instead
of single games cuts the variance of the Elo/LLR estimate (~30-40% fewer
games for the same error, as in Stockfish's Fishtest pair statistics).

Usage:
  scripts/pentanomial_sprt.py <file.pgn> [candidate_name] [elo0] [elo1]
                              [alpha] [beta]
Defaults: candidate_name=candidate elo0=0 elo1=5 alpha=0.05 beta=0.05
"""
import math
import re
import sys


def parse_pgn(path, cand_name):
    games = []
    tags = {}
    with open(path, "r", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if line.startswith("[") and line.endswith("]"):
                parts = line[1:-1].split(" ", 1)
                if len(parts) == 2:
                    tags[parts[0]] = parts[1].strip('"')
            elif line == "" and tags:
                games.append(tags)
                tags = {}
        if tags:
            games.append(tags)

    pairs = {}
    for g in games:
        res = g.get("Result", "*")
        if res == "1-0":
            pts = 1.0
        elif res == "0-1":
            pts = 0.0
        elif res == "1/2-1/2":
            pts = 0.5
        else:
            continue
        white = g.get("White", "")
        black = g.get("Black", "")
        if white == cand_name:
            cand_pts = pts
        elif black == cand_name:
            cand_pts = 1.0 - pts
        else:
            continue
        key = (g.get("Round", ""), g.get("FEN", ""))
        pairs.setdefault(key, []).append(cand_pts)
    return pairs


def elo_from_score(s):
    s = min(max(s, 1e-9), 1 - 1e-9)
    return -400.0 * math.log10(1.0 / s - 1.0)


def win_prob(elo):
    return 1.0 / (1.0 + 10.0 ** (-elo / 400.0))


def main():
    args = sys.argv[1:]
    if not args:
        print(__doc__)
        sys.exit(2)
    path = args[0]
    cand = args[1] if len(args) > 1 else "candidate"
    elo0 = float(args[2]) if len(args) > 2 else 0.0
    elo1 = float(args[3]) if len(args) > 3 else 5.0
    alpha = float(args[4]) if len(args) > 4 else 0.05
    beta = float(args[5]) if len(args) > 5 else 0.05

    pairs = parse_pgn(path, cand)
    complete = [p for p in pairs.values() if len(p) == 2]
    single = [p[0] for p in pairs.values() if len(p) == 1]
    if not complete:
        sys.exit("no complete colour-reversed pairs found")

    xs = [sum(p) / 2.0 for p in complete]  # pair scores in {0,.25,.5,.75,1}
    n = len(xs)
    score = sum(xs) / n
    # Pentanomial category counts: pair points 0, 0.5, 1, 1.5, 2.
    cats = [0, 0, 0, 0, 0]
    for p in complete:
        pts = sum(p)
        cats[int(round(pts * 2))] += 1
    var = sum((x - score) ** 2 for x in xs) / max(n - 1, 1)
    se = math.sqrt(var / n) if n > 1 else float("nan")
    elo = elo_from_score(score)
    elo_lo = elo_from_score(score - 1.96 * se) if score - 1.96 * se > 0 else float("-inf")
    elo_hi = elo_from_score(score + 1.96 * se) if score + 1.96 * se < 1 else float("inf")

    # Normal-approximation SPRT on pair scores, sigma^2 from the sample.
    mu0 = win_prob(elo0)
    mu1 = win_prob(elo1)
    sigma2 = max(var, 1e-9)
    llr = 0.0
    for x in xs:
        llr += ((x - mu0) ** 2 - (x - mu1) ** 2) / (2.0 * sigma2)
    lo = math.log(beta / ((1.0 - alpha)))
    hi = math.log((1.0 - beta) / alpha)
    if llr >= hi:
        decision = "H1 accepted"
    elif llr <= lo:
        decision = "H0 accepted"
    else:
        decision = "inconclusive"

    games_total = sum(len(p) for p in pairs.values())
    print(f"file={path} candidate={cand}")
    print(f"games={games_total} pairs={n} single_unpaired={len(single)}")
    print(f"pentanomial[0,0.5,1,1.5,2_pair_points]={cats}")
    print(f"score={score * 100:.2f}% elo={elo:+.2f} +/- {1.96 * se * (400.0 * math.log10(math.e) / (score * (1 - score))):.2f} (95% CI) [{elo_lo:+.1f}, {elo_hi:+.1f}]")
    print(f"pair_sd={math.sqrt(var):.4f} single_game_equiv_se={math.sqrt(var / (2 * n)):.4f}")
    print(f"SPRT[{elo0},{elo1}] alpha={alpha} beta={beta} LLR={llr:.3f} bounds=[{lo:.2f},{hi:.2f}] -> {decision}")


if __name__ == "__main__":
    main()
