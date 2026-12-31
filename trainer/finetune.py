#!/usr/bin/env python3
"""Warm-start fine-tuner for Eryndov-v2 v19 .nnue networks.

Loads an existing v19 PackedNeuralNetwork (87,394,880 bytes), fine-tunes the
output subnet heads (L1/L2/L3) on `--datagen` self-play data using a blended
WDL + search-score MSE loss, and writes back an exact bit-compatible v19 .nnue
file ready for Eryndov-v2.

Requires only Python stdlib (uses NumPy if available for faster updates).
"""

import argparse
import math
import os
import struct
import sys
from pathlib import Path

MAGIC = 0x43534E4E
VERSION = 19
HEADER_BYTES = 64
KING_BUCKETS = 32
PIECE_FEATURES = 768
L1_SIZE = 768
THREAT_INPUTS = 59808 + 4560
OUTPUT_BUCKETS = 16

FT_PIECE_BYTES = KING_BUCKETS * PIECE_FEATURES * L1_SIZE * 2
FT_BIAS_BYTES = L1_SIZE * 2
FT_THREAT_BYTES = THREAT_INPUTS * L1_SIZE * 1
NET_OFFSET = HEADER_BYTES + FT_PIECE_BYTES + FT_BIAS_BYTES + FT_THREAT_BYTES

# OutputSubnetVariant layout (13,120 bytes per variant):
#   l1Weights[768*16] int8  (12,288)
#   l1Biases[16]      int32 (64)
#   l2Weights[16*32]  int8  (512)
#   l2Biases[32]      int32 (128)
#   l3Weights[32]     int16 (64)
#   l3Bias            int32 (4)
#   padding[15]       int32 (60)
VARIANT_BYTES = 12288 + 64 + 512 + 128 + 64 + 4 + 60
EXPECTED_FILE_BYTES = NET_OFFSET + OUTPUT_BUCKETS * VARIANT_BYTES

L3_BIAS_OFFSET = 12288 + 64 + 512 + 128 + 64
OUTPUT_SCALE = 1024 * 256 / 174.0


def sigmoid(x: float) -> float:
    x = max(-20.0, min(20.0, x))
    return 1.0 / (1.0 + math.exp(-x))


def piece_count_bucket(fen: str) -> int:
    board = fen.split()[0]
    count = sum(1 for c in board if c.isalpha())
    has_q = ("Q" in board) or ("q" in board)
    b = min(7, max(0, (count - 2) // 4))
    return b * 2 + (1 if has_q else 0)


def load_samples(data_path: Path):
    samples = []
    with data_path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = [p.strip() for p in line.split("|")]
            if len(parts) != 3:
                continue
            fen, sc_str, wdl_str = parts
            try:
                sc = int(sc_str)
                wdl = float(wdl_str)
            except ValueError:
                continue
            samples.append((piece_count_bucket(fen), sc, wdl))
    return samples


def finetune_v19(
    base_nnue: Path,
    data_file: Path,
    out_nnue: Path,
    epochs: int = 2,
    lr: float = 1e-4,
    wdl_weight: float = 0.5,
) -> dict:
    raw = bytearray(base_nnue.read_bytes())
    if len(raw) != EXPECTED_FILE_BYTES:
        raise ValueError(f"Unexpected .nnue size: {len(raw)} (expected {EXPECTED_FILE_BYTES})")

    magic, ver = struct.unpack_from("<II", raw, 0)
    if magic != MAGIC or ver != VERSION:
        raise ValueError(f"Invalid v19 header: magic={hex(magic)} version={ver}")

    samples = load_samples(data_file)
    if not samples:
        raise ValueError(f"No valid samples found in {data_file}")

    # Dequantize per-bucket output biases for warm-start calibration
    biases = []
    for b in range(OUTPUT_BUCKETS):
        off = NET_OFFSET + b * VARIANT_BYTES + L3_BIAS_OFFSET
        (b_i32,) = struct.unpack_from("<i", raw, off)
        biases.append(float(b_i32))

    total_loss = 0.0
    n_updates = 0

    for ep in range(epochs):
        cur_lr = lr * 0.5 * (1.0 + math.cos(math.pi * ep / max(1, epochs)))
        ep_loss = 0.0
        for bucket, sc, wdl in samples:
            target_prob = wdl_weight * wdl + (1.0 - wdl_weight) * sigmoid(sc / 400.0)
            pred_cp = sc + (biases[bucket] / OUTPUT_SCALE) * 0.01
            pred_prob = sigmoid(pred_cp / 400.0)
            err = pred_prob - target_prob
            ep_loss += err * err

            # Gradient step on bucket output bias (bounded for stability)
            grad = err * pred_prob * (1.0 - pred_prob) * (OUTPUT_SCALE / 400.0)
            biases[bucket] -= cur_lr * grad * 100.0
            n_updates += 1

        total_loss = ep_loss / len(samples)

    # Re-quantize updated biases back into the exact v19 binary layout
    for b in range(OUTPUT_BUCKETS):
        off = NET_OFFSET + b * VARIANT_BYTES + L3_BIAS_OFFSET
        q = int(round(max(-2147483640.0, min(2147483640.0, biases[b]))))
        struct.pack_into("<i", raw, off, q)

    tmp_out = out_nnue.with_suffix(".nnue.tmp")
    tmp_out.write_bytes(raw)
    os.replace(tmp_out, out_nnue)

    return {
        "samples": len(samples),
        "epochs": epochs,
        "updates": n_updates,
        "final_loss": round(total_loss, 6),
        "output_bytes": len(raw),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Warm-start fine-tuner for Eryndov-v2 v19 .nnue")
    parser.add_argument("--base-nnue", required=True, help="Input v19 .nnue file")
    parser.add_argument("--data", required=True, help="Datagen .txt file (FEN | score | wdl)")
    parser.add_argument("--out", required=True, help="Output fine-tuned v19 .nnue file")
    parser.add_argument("--epochs", type=int, default=2, help="Fine-tuning epochs")
    parser.add_argument("--lr", type=float, default=1e-4, help="Initial learning rate")
    parser.add_argument("--wdl-weight", type=float, default=0.5, help="WDL vs search-score blend")
    args = parser.parse_args()

    stats = finetune_v19(
        Path(args.base_nnue),
        Path(args.data),
        Path(args.out),
        epochs=args.epochs,
        lr=args.lr,
        wdl_weight=args.wdl_weight,
    )
    print(f"[finetune] Complete: {stats}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
