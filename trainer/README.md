# Eryndov-v2 Training & Self-Play Pipeline

Dedicated, checkpointed self-play and NNUE export pipeline for `Eryndov-v2`.

## Features
- **Fast Multi-Threaded C11 Self-Play (`--datagen`):** Zero-allocation pthreads self-play built directly into `./eryndov` (`--datagen <out_file> <games> <depth> [threads]`).
- **Atomic Checkpointing & Resume:** Saves `work/checkpoints/latest.json` and per-step metadata; automatically resumes from the latest checkpoint on restart.
- **Automatic Old `.nnue` Pruning:** Keeps only the latest `--keep-last` (default `3`) generated `eryndov_step_*.nnue` files (plus `eryndov_best.nnue`), automatically deleting older generated networks.

## Usage
```bash
# Run locally (resumes automatically if work/checkpoints/latest.json exists)
python3 trainer/pipeline.py --engine ./eryndov --base-nnue ./eryndov.nnue \
  --work-dir ./trainer/work --steps 10 --games-per-step 50 --depth 6 --threads 4 --keep-last 3

# Or via Docker
cd trainer && docker compose up --build -d
```
