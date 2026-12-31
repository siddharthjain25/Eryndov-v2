#!/usr/bin/env python3
"""Checkpoint manager for Eryndov-v2 NNUE training & self-play pipeline.

Handles:
- Atomic checkpoint state persistence (latest.json + per-step metadata)
- Checkpointed .nnue exports (eryndov_step_<N>.nnue)
- Automatic pruning of older generated .nnue files while preserving best.nnue
"""

import json
import os
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional


class CheckpointManager:
    def __init__(self, work_dir: str, keep_last: int = 3):
        self.work_dir = Path(work_dir)
        self.ckpt_dir = self.work_dir / "checkpoints"
        self.nnue_dir = self.work_dir / "nnue_exports"
        self.keep_last = max(1, keep_last)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.nnue_dir.mkdir(parents=True, exist_ok=True)
        self.latest_file = self.ckpt_dir / "latest.json"

    def load_latest(self) -> Optional[Dict[str, Any]]:
        if not self.latest_file.exists():
            return None
        with self.latest_file.open("r", encoding="utf-8") as f:
            return json.load(f)

    def save_checkpoint(
        self,
        step: int,
        nnue_src_path: str,
        metrics: Dict[str, Any],
        is_best: bool = False,
    ) -> Path:
        nnue_name = f"eryndov_step_{step:06d}.nnue"
        nnue_dst = self.nnue_dir / nnue_name
        tmp_dst = self.nnue_dir / (nnue_name + ".tmp")

        shutil.copy2(nnue_src_path, tmp_dst)
        os.replace(tmp_dst, nnue_dst)

        if is_best:
            best_dst = self.nnue_dir / "eryndov_best.nnue"
            best_tmp = self.nnue_dir / "eryndov_best.nnue.tmp"
            shutil.copy2(nnue_dst, best_tmp)
            os.replace(best_tmp, best_dst)

        state = {
            "step": step,
            "timestamp": time.time(),
            "nnue_path": str(nnue_dst),
            "is_best": is_best,
            "metrics": metrics,
        }

        step_json = self.ckpt_dir / f"ckpt_step_{step:06d}.json"
        with step_json.open("w", encoding="utf-8") as f:
            json.dump(state, f, indent=2)

        tmp_latest = self.ckpt_dir / "latest.json.tmp"
        with tmp_latest.open("w", encoding="utf-8") as f:
            json.dump(state, f, indent=2)
        os.replace(tmp_latest, self.latest_file)

        self.prune_old_checkpoints()
        return nnue_dst

    def prune_old_checkpoints(self) -> List[Path]:
        """Delete older generated .nnue and .json checkpoints beyond keep_last."""
        deleted: List[Path] = []
        nnue_files = sorted(self.nnue_dir.glob("eryndov_step_*.nnue"))
        if len(nnue_files) > self.keep_last:
            for old in nnue_files[: -self.keep_last]:
                old.unlink(missing_ok=True)
                deleted.append(old)

        json_files = sorted(self.ckpt_dir.glob("ckpt_step_*.json"))
        if len(json_files) > self.keep_last:
            for old in json_files[: -self.keep_last]:
                old.unlink(missing_ok=True)
                deleted.append(old)

        return deleted
