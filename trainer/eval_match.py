#!/usr/bin/env python3
"""Head-to-head UCI match between two NNUE files using the same engine binary."""

import argparse
import math
import sys
import time

try:
    import chess
    import chess.engine
except ImportError:
    print("Error: python-chess is required. Install with: pip install python-chess", file=sys.stderr)
    sys.exit(1)

OPENINGS = [
    ["e2e4", "e7e5", "g1f3", "b8c6"],
    ["d2d4", "d7d5", "c2c4", "e7e6"],
    ["e2e4", "c7c5", "g1f3", "d7d6"],
    ["d2d4", "g8f6", "c2c4", "g7g6"],
    ["e2e4", "e7e6", "d2d4", "d7d5"],
    ["c2c4", "e7e5", "b1c3", "g8f6"],
    ["g1f3", "d7d5", "d2d4", "g8f6"],
    ["e2e4", "c7c6", "d2d4", "d7d5"],
    ["d2d4", "d7d5", "g1f3", "g8f6", "c2c4", "c7c6"],
    ["e2e4", "e7e5", "g1f3", "g8f6"],
]


def play_game(eng_w, eng_b, opening, base_time, inc):
    board = chess.Board()
    for uci in opening:
        board.push_uci(uci)

    wtime = base_time
    btime = base_time

    while not board.is_game_over(claim_draw=True) and board.fullmove_number <= 200:
        eng = eng_w if board.turn == chess.WHITE else eng_b
        limit = chess.engine.Limit(
            white_clock=max(0.05, wtime),
            black_clock=max(0.05, btime),
            white_inc=inc,
            black_inc=inc,
        )
        t0 = time.monotonic()
        res = eng.play(board, limit)
        dt = time.monotonic() - t0
        if board.turn == chess.WHITE:
            wtime = wtime - dt + inc
            if wtime <= 0:
                return "0-1", "white_timeout"
        else:
            btime = btime - dt + inc
            if btime <= 0:
                return "1-0", "black_timeout"
        if res.move is None or res.move not in board.legal_moves:
            return ("0-1" if board.turn == chess.WHITE else "1-0"), "illegal"
        board.push(res.move)

    if board.is_game_over(claim_draw=True):
        return board.result(claim_draw=True), "normal"
    return "1/2-1/2", "max_moves"


def main():
    p = argparse.ArgumentParser(description="Compare two NNUE files head-to-head.")
    p.add_argument("--engine", default="./eryndov", help="Path to engine binary")
    p.add_argument("--base", required=True, help="Path to base .nnue file")
    p.add_argument("--cand", required=True, help="Path to candidate .nnue file")
    p.add_argument("--games", type=int, default=20, help="Number of games (even recommended)")
    p.add_argument("--base-time", type=float, default=5.0, help="Base time in seconds (default: 5.0)")
    p.add_argument("--inc", type=float, default=0.05, help="Increment in seconds (default: 0.05)")
    p.add_argument("--hash", type=int, default=32, help="Hash MB per engine")
    args = p.parse_args()

    eng_base = chess.engine.SimpleEngine.popen_uci(args.engine)
    eng_cand = chess.engine.SimpleEngine.popen_uci(args.engine)
    eng_base.configure({"EvalFile": args.base, "Hash": args.hash, "Threads": 1})
    eng_cand.configure({"EvalFile": args.cand, "Hash": args.hash, "Threads": 1})

    w = d = l = 0
    timeouts = 0
    try:
        for i in range(args.games):
            opening = OPENINGS[(i // 2) % len(OPENINGS)]
            cand_is_white = (i % 2 == 0)
            if cand_is_white:
                result, reason = play_game(eng_cand, eng_base, opening, args.base_time, args.inc)
            else:
                result, reason = play_game(eng_base, eng_cand, opening, args.base_time, args.inc)

            if "timeout" in reason:
                timeouts += 1

            if result == "1/2-1/2":
                d += 1
                tag = "D"
            elif (result == "1-0" and cand_is_white) or (result == "0-1" and not cand_is_white):
                w += 1
                tag = "W"
            else:
                l += 1
                tag = "L"

            score = w + 0.5 * d
            print(f"Game {i + 1:2d}/{args.games} ({'W' if cand_is_white else 'B'}): {result:7s} [{tag}] ({reason}) | Cand +{w} ={d} -{l} ({score:.1f}/{i + 1})", flush=True)
    finally:
        eng_base.quit()
        eng_cand.quit()

    total = w + d + l
    score = w + 0.5 * d
    pct = score / total if total else 0.5
    if 0.0 < pct < 1.0:
        elo = -400.0 * math.log10(1.0 / pct - 1.0)
        elo_str = f"{elo:+.1f} Elo"
    else:
        elo_str = "+inf Elo" if pct >= 1.0 else "-inf Elo"

    print(f"\nFinal (Candidate vs Base): +{w} ={d} -{l} ({score:.1f}/{total}, {pct*100:.1f}%, {elo_str}), timeouts={timeouts}")


if __name__ == "__main__":
    main()
