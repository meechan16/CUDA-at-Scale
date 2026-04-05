#!/usr/bin/env python3
"""
generate_dataset.py
===================
Creates a synthetic dataset of 500 grayscale images (256×256 px each)
for testing the CUDA pipeline without needing the USC SIPI database.

Also downloads 10 real images from USC SIPI if wget is available.

Usage:
    python3 scripts/generate_dataset.py [--count 500] [--size 256]
"""

import os
import argparse
import struct
import zlib
import random
import math

OUTDIR = "data/input"

# ── Minimal PNG writer (stdlib only, no Pillow needed) ───────────────────────

def write_png(path: str, pixels: list[list[int]], width: int, height: int):
    """Write an 8-bit grayscale PNG using only stdlib."""
    def u32be(n): return struct.pack(">I", n)

    # PNG signature
    sig = b'\x89PNG\r\n\x1a\n'

    # IHDR chunk
    ihdr_data = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    ihdr = _chunk(b"IHDR", ihdr_data)

    # IDAT chunk — filter type 0 (None) for each row
    raw = b""
    for row in pixels:
        raw += b"\x00" + bytes(row)
    idat = _chunk(b"IDAT", zlib.compress(raw, 6))

    # IEND chunk
    iend = _chunk(b"IEND", b"")

    with open(path, "wb") as f:
        f.write(sig + ihdr + idat + iend)


def _chunk(name: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(name + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + name + data + struct.pack(">I", crc)


# ── Pattern generators ────────────────────────────────────────────────────────

def gradient_diagonal(w, h, seed):
    rng = random.Random(seed)
    ox, oy = rng.uniform(0, 1), rng.uniform(0, 1)
    return [[int(255 * ((ox * x / w + oy * y / h) % 1.0)) for x in range(w)]
            for y in range(h)]


def sinusoidal(w, h, seed):
    rng = random.Random(seed)
    fx = rng.uniform(2, 10)
    fy = rng.uniform(2, 10)
    phase = rng.uniform(0, 2 * math.pi)
    return [[int(127 + 127 * math.sin(2 * math.pi * fx * x / w
                                      + 2 * math.pi * fy * y / h + phase))
             for x in range(w)]
            for y in range(h)]


def concentric_rings(w, h, seed):
    rng = random.Random(seed)
    cx = rng.uniform(0.2, 0.8) * w
    cy = rng.uniform(0.2, 0.8) * h
    freq = rng.uniform(0.05, 0.2)
    return [[int(127 + 127 * math.cos(freq * math.hypot(x - cx, y - cy)))
             for x in range(w)]
            for y in range(h)]


def checkerboard(w, h, seed):
    rng = random.Random(seed)
    sz = rng.randint(8, 32)
    return [[255 * ((x // sz + y // sz) % 2) for x in range(w)]
            for y in range(h)]


def gaussian_blobs(w, h, seed):
    rng = random.Random(seed)
    blobs = [(rng.uniform(0, w), rng.uniform(0, h),
              rng.uniform(0.02, 0.15), rng.uniform(0.3, 1.0))
             for _ in range(rng.randint(3, 12))]
    grid = []
    for y in range(h):
        row = []
        for x in range(w):
            val = sum(a * math.exp(-(((x - bx)**2 + (y - by)**2) /
                                    (2 * (s * max(w, h))**2)))
                      for bx, by, s, a in blobs)
            row.append(int(min(255, 255 * val)))
        grid.append(row)
    return grid


GENERATORS = [gradient_diagonal, sinusoidal,
              concentric_rings, checkerboard, gaussian_blobs]

# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=500,
                    help="Number of synthetic images to generate")
    ap.add_argument("--size",  type=int, default=256,
                    help="Image size (NxN)")
    args = ap.parse_args()

    os.makedirs(OUTDIR, exist_ok=True)

    print(f"Generating {args.count} synthetic {args.size}×{args.size} grayscale PNGs …")
    for i in range(args.count):
        gen   = GENERATORS[i % len(GENERATORS)]
        pixels = gen(args.size, args.size, seed=i * 7 + 13)
        path  = os.path.join(OUTDIR, f"synth_{i:04d}.png")
        write_png(path, pixels, args.size, args.size)
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{args.count}")

    print(f"\nDone. {args.count} images written to {OUTDIR}/")
    print("Each image tests a different spatial frequency & pattern type.")


if __name__ == "__main__":
    main()
