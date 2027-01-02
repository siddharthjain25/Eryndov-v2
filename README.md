# Eryndov-v2

A high-performance, from-scratch **pure C11** UCI chess engine designed for **100% bit-for-bit NNUE evaluation parity** with the v19 `eryndov.nnue` network, zero heap allocations in the search hot path, and clean cross-architecture performance (ARMv8 NEON & x86-64 AVX2/BMI2/SSE4/AVX-512).

---

## 1. Engine Features

### Board Representation & Move Generation
- **Bitboards & Magic Bitboards:** Fast sliding-piece attack tables with optional hardware `PEXT` (`-mbmi2 -DUSE_PEXT`).
- **Dedicated Staged Move Generation:** Lazy `MovePicker` emitting TT move → SEE-winning captures → killers → countermove → quiet moves (`movegen_quiets()`) → SEE-losing captures, plus O(1) `movegen_is_legal()`, `movegen_captures()`, and `movegen_quiet_checks()`.
- **Full Chess960 (FRC / DFRC) Support:** Castling legality, king-captures-rook and standard castling UCI notation (`UCI_Chess960`), and Zobrist hashing.
- **Cuckoo Hashing:** O(1) upcoming repetition detection (`src/cuckoo.c`) alongside 50-move and 3-fold draw checks.

### Search & Pruning Architecture
- **Core Search:** Iterative Deepening with Aspiration Windows (`delta = 25`), Negamax Alpha-Beta, Principal Variation Search (PVS), and Quiescence Search (`qsearch`) with TT probing/storing, `tte.eval` reuse, Delta Pruning, and ply-0 SEE-guarded quiet checks.
- **Pruning & Reductions:**
  - **Reverse Futility Pruning (RFP):** `improving` and `tt_pv`-aware static-eval pruning (`depth <= 6`).
  - **Null-Move Pruning (NMP):** Zugzwang-safe non-pawn material guard (`R = 3 + depth / 4`) with **verification search** at `depth >= 12`.
  - **ProbCut:** Reduced-depth capture cutoffs (`depth >= 5`, `beta + 133`) with TT pre-guard and `qsearch` pre-check.
  - **Razoring:** Shallow alpha-cutoff verification (`depth <= 3`).
  - **Late Move Pruning (LMP) & Futility Pruning:** `improving`-aware quiet move pruning at shallow depths.
  - **History Pruning:** Prunes deeply negative quiet moves at `depth <= 4`.
  - **SEE Pruning:** Prunes losing captures (`SEE < 0` in `qsearch`, `SEE < -90 * depth` at `depth <= 6`) and losing quiets (`SEE < -25 * depth * depth` at `depth <= 6`).
  - **Fixed-Point Late Move Reductions (LMR):** `LmrScale = 1024` tables for both quiets and captures with modifiers for `pv_node`, `tt_pv`, `tt_capture`, `refutation` (killers/countermoves), `cutnode`, `improving`, `gives_check`, and history, plus **deeper/shallower re-search**.
  - **Internal Iterative Reduction (IIR):** `depth--` when no TT move is found at `depth >= 3`.
- **Extensions:**
  - **Check Extensions** and **Singular Extensions** (`depth >= 3`) with double extensions, multi-cut returns, and negative extensions.
- **Move Ordering & Evaluation Refinement:**
  - **Staged Move Picker** with **TT Move First**, **SEE-Ordered Captures** (`MVV-LVA + cap_hist[12][64][6]` with capture-history malus), **Killer Moves (2/ply)**, **Countermove Heuristic**, **Main History**, and **1/2/4/6-ply Continuation History** (`cont_hist[12][64][12][64]`) with pre-cached ply pointers.
  - **TT Prefetching (`tt_prefetch`)**, **`tt_pv` tracking**, **TT Static-Eval Reuse** (in both `negamax` and `qsearch`), and **TT-Bound Eval Refinement** for RFP/NMP/Razoring.
  - **Pawn, Non-Pawn, Material & 1/2-ply Continuation Correction History** (`CORR_HIST_SIZE = 16384`).
- **Endgame Scaling (`src/endgame.c`):**
  - Exact insufficient-material draws (`KvK`, `KNvK`, `KBvK`, `KNNvK`).
  - Opposite-colored bishop scaling, pawnless-fortress scaling (`KRB vs KR`, etc.), and 50-move rule damping.

### Parallelism, Memory & UCI
- **Lazy SMP & NUMA:** Multi-threaded search (`Threads`) with `libnuma` node allocation/pinning (`NUMA=1`) and shared Transposition Table (`Hash`) with Linux Transparent Huge Pages (`MADV_HUGEPAGE`).
- **Race-Free Non-Blocking UCI (`src/uci.c`):** Asynchronous search controller thread supporting instant `stop`, `quit`, `go infinite`, `Move Overhead` (default `100` ms), `Hash`, `Threads`, `MultiPV`, `SyzygyPath`, `UCI_Chess960`, and `EvalFile`.
- **Time Management:** `game_ply`-scaled moves-to-go allocation, `Move Overhead` subtraction, `<10s` low-clock panic mode, **Node-Based TM** (root node fraction on best move), **multi-depth best-move stability**, and **score-drop instability scaling** (clamped to `[0.50, 1.50]`).

---

## 2. NNUE Architecture & Exact Compatibility Contract

`Eryndov-v2` loads the v19 binary `.nnue` format (`magic = 0x43534E4E`, `version = 19`, 64-byte header, `87,394,880` bytes) with **100% bit-for-bit centipawn parity**:

```text
Input Layer (Dual Perspective: STM & NSTM):
  - Piece Features:      32 king buckets × 768 (12 piece types × 64 squares, horizontal symmetry) → int16_t[768]
  - Threat Features:     59,808 non-king piece-attacks-piece features (pawn ranks 1/8 excluded, victim slots {2,5,4,4,5,0})
  - Pawn-Pair Features:  4,560 same/adjacent-file pawn-pair features (indices 59,808..64,367)
  - Threat Accumulator:  int8_t weights summed into int16_t[768] per perspective

Activation:
  - Sum piece_acc + threat_acc → clamp [0, 255] → Pairwise multiply halves [0..383] × [384..767] >> 9 → uint8_t[384] × 2 = uint8_t[768]

Output Network (16 variants = 8 piece-count buckets × queen presence):
  - L1 (768 → 16):  int8_t grouped weights (HiddenWeightIndex), sparse 4-byte zero-group skipping, CReLU [0, 127]
  - L2 (16 → 32):   int8_t grouped weights, CReLU [0, 127]
  - L3 (32 → 1):    int16_t weights + int32_t bias → / ((1024 * 256) / 174) → game-phase scaling (52 + phase) / 64
```

- **Incremental Updates:** Per-move dirty-piece tracking in `StateInfo` updates both `piece_acc` and `threat_acc` (including slider rays blocked/unblocked and pawn-pair deltas) with lazy ancestor walk-back (`NNUE_MAX_WALK = 8`) and a 64-slot `(bucket × mirror)` refresh cache.
- **SIMD Backends (`src/nnue_simd.h`):** AVX-512, AVX2, SSE4.1, ARMv8 NEON (with both `vdotq_s32` dotprod and `vmull_s8`/`vpaddlq_s16`/`vpaddq_s32` non-dotprod paths), and portable scalar fallback (`make scalar`).

---

## 3. Build System & CLI Commands

```bash
# Native release build (-std=c11 -O3 -march=native -Wall -Wextra -Werror)
make release

# Portable x86-64 AVX2 + BMI2 build (matches Render / cloud x86-64 CPUs)
make release PORTABLE=1 AVX2=1 PEXT=1

# Portable SSE4.1 build
make release PORTABLE=1 SSE4=1

# Debug builds & scalar parity build
make debug          # -O1 -g -fsanitize=address,undefined
make debug-nosan    # -O1 -g (assertions enabled, no ASan)
make scalar         # release with -DNNUE_FORCE_SCALAR

# Optional flags: AVX512=1, AVX2=1, SSE4=1, NEON=1, PEXT=1, NUMA=1
```

### CLI Modes
```bash
./eryndov                                                    # Start UCI loop
./eryndov --perft                                            # Run 8-position standard + Chess960 perft suite
./eryndov --eval-file eryndov.nnue --bench 8                 # Deterministic search benchmark
./eryndov --eval-file eryndov.nnue --eval-test fens.txt      # Raw centipawn parity check
./eryndov --eval-file eryndov.nnue --nnue-selftest 20000     # Incremental vs. full-refresh verifier
./eryndov --eval-file eryndov.nnue --datagen out.txt 50 6 4  # Multi-threaded self-play datagen
```

---

## 4. Test & Verification Results

All tests below were run on a **Raspberry Pi 4 (aarch64, ARMv8 NEON without dotprod, 4 GB RAM, GCC 14.2)** with `-Wall -Wextra -Werror` (0 warnings).

### 4.1 Perft Verification (`./eryndov --perft`)
**8/8 passed** (standard + Chess960, 44.6–107.4 MNPS):
- Startpos (d5): `4,865,609` PASS
- Kiwipete (d4): `4,085,603` PASS
- Pos 3 (d5): `674,624` PASS
- Pos 4 (d4): `422,333` PASS
- Pos 5 (d4): `2,103,487` PASS
- Pos 6 (d4): `3,894,594` PASS
- Chess960 Startpos `AHah` (d4): `197,281` PASS
- Chess960 Kiwipete `AHah` (d4): `4,085,603` PASS

### 4.2 Bit-for-Bit NNUE Evaluation Parity (`--eval-test`)
| Position | `Eryndov-v2` (NEON) | `Eryndov-v2` (Scalar) | Original `Eryndov` |
| :--- | :---: | :---: | :---: |
| `startpos` | **33** | **33** | **33** |
| `1. Nc3` | **-16** | **-16** | **-16** |
| `1. e4` | **-32** | **-32** | **-32** |
| `1. Nf3` | **-10** | **-10** | **-10** |

### 4.3 Incremental Accumulator Self-Test (`--nnue-selftest 20000`)
- **107,560 checks (59,038 incremental updates), 0 mismatches** across 9 FENs (startpos, Kiwipete, castling, en passant, promotions, and 2 Chess960 positions).
- In-search `#ifndef NDEBUG` assertions (`./eryndov-debug-nosan --bench 4`): **0 mismatches** across 16,737 nodes.

### 4.4 Performance & Search Optimization Progression
- **Incremental Accumulator Speedup (`--bench 6`, `eryndov.nnue`):**
  - Before (full refresh): `260,011 nodes in 14,741 ms (17,638 nps)`
  - After (incremental deltas + cache fix): `90,883 nodes in 2,084 ms (43,609 nps)` — **2.47× NPS / 7.07× wall-clock speedup**.
- **Middlegame Tree Efficiency (Game 3 ply 51, `go depth 10`, `Hash=64`, `Threads=1`):**
  - `64,237 nodes (1,127 ms, 57.0 kNPS)` → `54,259 nodes (805 ms, 67.4 kNPS)` (capture-only movegen + `cap_hist` + history pruning) → **`39,235 nodes (650 ms, 60.4 kNPS, bestmove b3d1)`** (TT eval reuse & bound refinement).
- **`startpos go movetime 1000` (`Hash=64`, `Threads=1`):**
  - Reached **depth 11 / seldepth 25** (`48,182–59,600 nodes`, **63.0–74.1 kNPS**, `bestmove e2e4`), matching original `Eryndov`'s completed depth 11 (`52.2 kNPS`).
- **Live Lichess Verification (`Render` x86-64 `AVX2+BMI2`):**
  - Held the original reference engine to a **116-move Chess960 draw (`1/2-1/2`)** at `120+2`, finishing ahead on the clock (`0:09` vs. `0:04`) with zero errors, crashes, or timeouts.

---

## 5. Trainer & Self-Play Pipeline (`trainer/`)

`trainer/` provides a self-contained, resumable self-play and checkpointed `.nnue` pipeline with **automatic deletion of older generated `.nnue` checkpoints**.

### Run Locally
```bash
python3 trainer/pipeline.py \
  --engine ./eryndov \
  --base-nnue ./eryndov.nnue \
  --work-dir ./trainer/work \
  --steps 10 \
  --games-per-step 50 \
  --depth 6 \
  --threads 4 \
  --keep-last 3
```
- **Resume:** Automatically resumes from `trainer/work/checkpoints/latest.json` if interrupted.
- **Auto-Pruning:** Retains only the latest `--keep-last` `eryndov_step_*.nnue` files (plus `eryndov_best.nnue`), automatically deleting older generated `.nnue` files.
- **Verified Smoke Test:** 3 steps × 2 games (depth 3, 2 threads, `--keep-last 2`) ran at **130–174 pos/s** and automatically pruned `eryndov_step_000001.nnue` on Step 3.

### Run via Docker
```bash
cd trainer
docker compose up --build -d
```

---

## 6. Deployment Guides

### Render (`deploy/render/`)
1. Connect your GitHub repository as a Docker Web Service on Render.
2. Set **Dockerfile Path** to `deploy/render/Dockerfile` (builds with `make release PORTABLE=1 AVX2=1 PEXT=1` to avoid build-vs-runtime CPU `SIGILL`).
3. Set environment variable `LICHESS_BOT_TOKEN` to your Lichess Bot API token.
4. `deploy/render/start.sh` injects the token into `deploy/render/config.yml`, launches `keep_alive.py` on `$PORT`, and runs `lichess-bot.py`.

### Local / Raspberry Pi (`lichess-bot`)
Use these UCI options in `config.yml`:
```yaml
engine:
  dir: "/path/to/Eryndov-v2"
  name: "eryndov"
  protocol: "uci"
  move_overhead: 200
  uci_options:
    EvalFile: "/path/to/Eryndov-v2/eryndov.nnue"
    Hash: 64
    Threads: 1
    Move Overhead: 100
    UCI_Chess960: false
```

---

## 7. Project Structure

```text
Eryndov-v2/
├── LICENSE
├── Makefile
├── README.md
├── eryndov.nnue
├── deploy/render/        # Render Dockerfile (with local Polyglot book), start.sh, keep_alive.py, config.yml
├── src/                  # Pure C11 engine (bitboard, position, movegen, nnue, search, tt, datagen, uci, ...)
├── tests/uci_match.py    # Self-contained UCI match runner (Standard & Chess960)
└── trainer/              # Checkpointed self-play & NNUE pipeline (pipeline.py, checkpoint.py, Docker)
```

---

## 8. License

This project is licensed under the **MIT License** — see [LICENSE](LICENSE) for details. Bundled Syzygy probing code in `src/fathom/` is MIT-licensed by its original authors.
