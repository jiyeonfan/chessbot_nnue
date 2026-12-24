#!/usr/bin/env python3
"""Average raw bullet checkpoints (f32 export-order weights) and quantise them
into a quantised.bin (SWA / weight averaging) for plain 128- or 256-wide nets.

Usage:
  scripts/swa.py --check <raw.bin> <quantised.bin>   # verify quantisation matches
  scripts/swa.py --out <swa.bin> <raw1.bin> <raw2.bin> [...]
"""
import argparse
import struct
import sys

QA, QB = 255, 64


def layout(hidden):
    n0w = 768 * hidden
    n0b = hidden
    n1w = 2 * hidden
    n1b = 1
    return n0w, n0b, n1w, n1b, n0w + n0b + n1w + n1b


def detect(raw_size_bytes):
    if raw_size_bytes % 4:
        sys.exit(f"raw.bin size {raw_size_bytes} is not a multiple of 4")
    n = raw_size_bytes // 4
    for hidden in (128, 256):
        if n == layout(hidden)[4]:
            return hidden
    sys.exit(f"unexpected raw.bin weight count {n} (expected 128- or 256-wide plain net)")


def load_raw(path):
    data = open(path, "rb").read()
    hidden = detect(len(data))
    n = layout(hidden)[4]
    return hidden, list(struct.unpack(f"<{n}f", data))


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


def quantise(hidden, weights):
    n0w, n0b, n1w, n1b, total = layout(hidden)
    l0w = q_i16(weights[:n0w], QA)
    l0b = q_i16(weights[n0w:n0w + n0b], QA)
    l1w = q_i16(weights[n0w + n0b:n0w + n0b + n1w], QB)
    l1b = q_i16(weights[n0w + n0b + n1w:total], QA * QB)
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
        hidden, weights = load_raw(raw_path)
        got = quantise(hidden, weights)
        want = open(quant_path, "rb").read()
        data_end = 2 * layout(hidden)[4]
        # bullet's padding bytes after the weight data carry no meaning (often
        # leftover buffer bytes); the engine only reads the weight region.
        if len(got) != len(want) or got[:data_end] != want[:data_end]:
            sys.exit(f"MISMATCH: quantise({raw_path}) != {quant_path}")
        print(f"OK: {raw_path} (hidden={hidden}) -> {quant_path} weight region byte-identical ({data_end} bytes)")
        return

    if not args.out or not args.raws:
        ap.error("need --out and at least one raw.bin")
    hidden = None
    acc = None
    for path in args.raws:
        h, w = load_raw(path)
        if hidden is None:
            hidden = h
        elif h != hidden:
            sys.exit(f"{path}: hidden width {h} does not match {hidden}")
        if acc is None:
            acc = w
        else:
            for i, v in enumerate(w):
                acc[i] += v
    inv = 1.0 / len(args.raws)
    acc = [v * inv for v in acc]
    blob = quantise(hidden, acc)
    open(args.out, "wb").write(blob)
    print(f"wrote {args.out} ({len(blob)} bytes, hidden={hidden}) averaging {len(args.raws)} checkpoints")


if __name__ == "__main__":
    main()
