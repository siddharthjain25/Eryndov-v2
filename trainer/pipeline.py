#!/usr/bin/env python3
"""Eryndov-v2 Self-Play & Checkpointed NNUE Training Pipeline.

Runs fast multi-threaded C11 `--datagen` self-play, tracks resumable checkpoints,
exports checkpointed .nnue snapshots, and automatically prunes older generated
.nnue files to keep disk usage bounded.
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from checkpoint import CheckpointManager
from finetune import finetune_v19


def run_datagen(engine_bin: str, eval_file: str, out_file: Path, games: int, depth: int, threads: int) -> None:
    cmd = [
        engine_bin,
        "--eval-file", eval_file,
        "--datagen", str(out_file),
        str(games),
        str(depth),
        str(threads),
    ]
    print(f"[selfplay] Running: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Eryndov-v2 Checkpointed Self-Play & NNUE Pipeline")
    parser.add_argument("--engine", default="../eryndov", help="Path to Eryndov-v2 binary")
    parser.add_argument("--base-nnue", default="../eryndov.nnue", help="Initial .nnue weights file")
    parser.add_argument("--work-dir", default="./work", help="Working directory for data & checkpoints")
    parser.add_argument("--steps", type=int, default=5, help="Number of self-play/checkpoint steps to run")
    parser.add_argument("--games-per-step", type=int, default=20, help="Self-play games per step")
    parser.add_argument("--depth", type=int, default=6, help="Search depth per self-play move")
    parser.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 2) - 1), help="Datagen worker threads")
    parser.add_argument("--keep-last", type=int, default=3, help="Number of generated .nnue checkpoints to retain")
    args = parser.parse_args()

    work_dir = Path(args.work_dir).resolve()
    data_dir = work_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    ckpt_mgr = CheckpointManager(str(work_dir), keep_last=args.keep_last)
    latest = ckpt_mgr.load_latest()

    if latest:
        start_step = int(latest["step"]) + 1
        current_nnue = latest["nnue_path"]
        print(f"[resume] Resuming from step {start_step} using {current_nnue}", flush=True)
    else:
        start_step = 1
        current_nnue = str(Path(args.base_nnue).resolve())
        print(f"[init] Starting fresh at step 1 using {current_nnue}", flush=True)

    engine_bin = str(Path(args.engine).resolve())

    for step in range(start_step, start_step + args.steps):
        t0 = time.monotonic()
        step_data = data_dir / f"selfplay_step_{step:06d}.txt"
        run_datagen(engine_bin, current_nnue, step_data, args.games_per_step, args.depth, args.threads)

        sample_count = sum(1 for _ in step_data.open("r", encoding="utf-8")) if step_data.exists() else 0

        # Warm-start fine-tune current v19 .nnue on the newly generated self-play data
        candidate_nnue = work_dir / f"candidate_step_{step:06d}.nnue"
        ft_stats = finetune_v19(Path(current_nnue), step_data, candidate_nnue, epochs=2, lr=1e-4)
        elapsed = time.monotonic() - t0

        metrics = {
            "games": args.games_per_step,
            "depth": args.depth,
            "samples": sample_count,
            "finetune": ft_stats,
            "elapsed_sec": round(elapsed, 2),
            "data_file": str(step_data),
        }

        exported = ckpt_mgr.save_checkpoint(
            step=step,
            nnue_src_path=str(candidate_nnue),
            metrics=metrics,
            is_best=(step == start_step and latest is None),
        )
        candidate_nnue.unlink(missing_ok=True)
        current_nnue = str(exported)
        kept = [p.name for p in sorted(ckpt_mgr.nnue_dir.glob("eryndov_step_*.nnue"))]
        print(f"[ckpt] Step {step} saved ({sample_count} samples in {elapsed:.1f}s). Retained NNUEs: {kept}", flush=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())
