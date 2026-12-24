#!/usr/bin/env python3
"""Average raw bullet checkpoints (f32 export-order weights) and quantise them
into a plain 128-hidden quantised.bin (SWA / weight averaging).

Usage:
  scripts/swa.py --check <raw.bin> <quantised.bin>   # verify quantisation matches
  scripts/swa.py --out <swa.bin> <raw1.bin> <raw2.bin> [...]
"""
import argparse
import struct
import sys

QA, QB = 255, 64
HIDDEN = 128
N0W = 768 * HIDDEN
N0B = HIDDEN
N1W = 2 * HIDDEN
N1B = 1
NUM_WEIGHTS = N0W + N0B + N1W + N1B


def load_raw(path):
    data = open(path, "rb").read()
    if len(data) != NUM_WEIGHTS * 4:
        sys.exit(f"{path}: unexpected raw.bin size {len(data)} (expected {NUM_WEIGHTS * 4})")
    return list(struct.unpack(f"<{NUM_WEIGHTS}f", data))


def q_i16(values, scale):
    out = []
    for v in values:
        q = int(round(v * scale))
        if q > 32767:
            q = 32767
        elif q < -32768:
            q = -32768
        out.append(q)
    return struct.pack(f"<{len(out)}h", *out)


def quantise(weights):
    l0w = q_i16(weights[:N0W], QA)
    l0b = q_i16(weights[N0W:N0W + N0B], QA)
    l1w = q_i16(weights[N0W + N0B:N0W + N0B + N1W], QB)
    l1b = q_i16(weights[N0W + N0B + N1W:NUM_WEIGHTS], QA * QB)
    blob = l0w + l0b + l1w + l1b
    pad = (-len(blob)) % 64
    return blob + b"\x00" * pad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", nargs=2, metavar=("RAW", "QUANT"))
    ap.add_argument("--out")
    ap.add_argument("raws", nargs="*")
    args = ap.parse_args()

    if args.check:
        raw_path, quant_path = args.check
        got = quantise(load_raw(raw_path))
        want = open(quant_path, "rb").read()
        data_end = 2 * NUM_WEIGHTS
        # bullet's padding bytes after the weight data carry no meaning (often
        # leftover buffer bytes); the engine only reads the weight region.
        if len(got) != len(want) or got[:data_end] != want[:data_end]:
            sys.exit(f"MISMATCH: quantise({raw_path}) != {quant_path}")
        print(f"OK: {raw_path} -> {quant_path} weight region byte-identical ({data_end} bytes)")
        return

    if not args.out or not args.raws:
        ap.error("need --out and at least one raw.bin")
    acc = None
    for path in args.raws:
        w = load_raw(path)
        if acc is None:
            acc = w
        else:
            for i, v in enumerate(w):
                acc[i] += v
    inv = 1.0 / len(args.raws)
    acc = [v * inv for v in acc]
    blob = quantise(acc)
    open(args.out, "wb").write(blob)
    print(f"wrote {args.out} ({len(blob)} bytes) averaging {len(args.raws)} checkpoints")


if __name__ == "__main__":
    main()
