#!/usr/bin/env python3
import subprocess
import sys
import time

NNUE_PATH = "/home/amalee/Eryndov/eryndov.nnue"
ENG_V2 = "/home/amalee/Eryndov-v2/eryndov"
ENG_ORIG = "/home/amalee/Eryndov/Eryndov"

FRC_FENS = [
    "bqnb1rkr/pppppppp/8/8/8/8/PPPPPPPP/BQNB1RKR w HFhf - 0 1",
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w HAha - 0 1",
    "bbqnnrkr/pppppppp/8/8/8/8/PPPPPPPP/BBQNNRKR w HFhf - 0 1",
    "nrkrbbqn/pppppppp/8/8/8/8/PPPPPPPP/NRKRBBQN w DBdb - 0 1",
    "rkbnqbnr/pppppppp/8/8/8/8/PPPPPPPP/RKBNQBNR w HAha - 0 1",
]

class UCIEngine:
    def __init__(self, name, path, chess960=False):
        self.name = name
        self.proc = subprocess.Popen(
            [path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        self.send("uci")
        self.wait_for("uciok")
        self.send("setoption name Hash value 64")
        self.send("setoption name Threads value 1")
        self.send(f"setoption name EvalFile value {NNUE_PATH}")
        if chess960:
            self.send("setoption name UCI_Chess960 value true")
        self.send("isready")
        self.wait_for("readyok")

    def send(self, cmd):
        self.proc.stdin.write(cmd + "\n")
        self.proc.stdin.flush()

    def wait_for(self, token, timeout=15.0):
        t0 = time.monotonic()
        lines = []
        while True:
            if self.proc.poll() is not None:
                raise RuntimeError(f"{self.name} crashed/exited with code {self.proc.returncode}")
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError(f"{self.name} EOF waiting for {token}")
            line = line.strip()
            lines.append(line)
            if line.startswith(token) or line == token:
                return lines
            if time.monotonic() - t0 > timeout:
                raise TimeoutError(f"{self.name} timed out waiting for {token}")

    def go(self, pos_cmd, wtime_ms, btime_ms, inc_ms):
        self.send(pos_cmd)
        self.send(f"go wtime {int(wtime_ms)} btime {int(btime_ms)} winc {int(inc_ms)} binc {int(inc_ms)}")
        t0 = time.monotonic()
        lines = self.wait_for("bestmove", timeout=max(10.0, (wtime_ms + btime_ms) / 1000.0 + 5.0))
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        bm = lines[-1].split()[1]
        last_score = None
        for l in reversed(lines):
            if " score " in l:
                parts = l.split()
                idx = parts.index("score")
                if idx + 2 < len(parts):
                    last_score = (parts[idx + 1], int(parts[idx + 2]))
                break
        return bm, elapsed_ms, last_score

    def new_game(self):
        self.send("ucinewgame")
        self.send("isready")
        self.wait_for("readyok")

    def quit(self):
        try:
            self.send("quit")
            self.proc.wait(timeout=3)
        except Exception:
            self.proc.kill()

def run_match(chess960=False, games=5, base_ms=5000, inc_ms=50, pgn_path="/tmp/match.pgn"):
    e_v2 = UCIEngine("Eryndov-v2", ENG_V2, chess960=chess960)
    e_orig = UCIEngine("Eryndov", ENG_ORIG, chess960=chess960)

    v2_w = v2_d = v2_l = 0
    errors = []
    pgn_entries = []

    for g in range(games):
        e_v2.new_game()
        e_orig.new_game()
        white = e_v2 if (g % 2 == 0) else e_orig
        black = e_orig if (g % 2 == 0) else e_v2

        fen = FRC_FENS[g % len(FRC_FENS)] if chess960 else None
        base_pos = f"position fen {fen}" if fen else "position startpos"
        moves = []
        clocks = [float(base_ms), float(base_ms)] # [W, B]
        result = "1/2-1/2"
        reason = "max_plies"

        for ply in range(240):
            side = ply % 2
            eng = white if side == 0 else black
            pos_cmd = base_pos + (" moves " + " ".join(moves) if moves else "")
            try:
                bm, dt_ms, score = eng.go(pos_cmd, max(10, clocks[0]), max(10, clocks[1]), inc_ms)
            except Exception as ex:
                reason = f"error: {ex}"
                errors.append(f"Game {g+1} ply {ply} ({eng.name}): {ex}")
                result = "0-1" if side == 0 else "1-0"
                break

            clocks[side] -= dt_ms
            if clocks[side] < -100:
                reason = f"timeout ({eng.name})"
                errors.append(f"Game {g+1} ply {ply}: {reason}")
                result = "0-1" if side == 0 else "1-0"
                break
            clocks[side] += inc_ms

            if bm in ("0000", "(none)"):
                # No legal moves: checkmate or stalemate
                if score and score[0] == "mate":
                    result = "0-1" if side == 0 else "1-0"
                    reason = "checkmate"
                else:
                    result = "1/2-1/2"
                    reason = "stalemate/no_moves"
                break

            moves.append(bm)
            if score and score[0] == "mate" and abs(score[1]) == 1 and score[1] > 0:
                # Mate in 1 just played
                result = "1-0" if side == 0 else "0-1"
                reason = "mate_in_1"
                break

        if result == "1-0":
            if white is e_v2: v2_w += 1
            else: v2_l += 1
        elif result == "0-1":
            if black is e_v2: v2_w += 1
            else: v2_l += 1
        else:
            v2_d += 1

        print(f"Game {g+1}/{games}: {white.name} vs {black.name} -> {result} ({len(moves)} plies, {reason})")
        sys.stdout.flush()

        pgn = [
            f'[Event "{"Chess960" if chess960 else "Standard"} Sanity Match"]',
            f'[White "{white.name}"]',
            f'[Black "{black.name}"]',
            f'[Result "{result}"]',
            f'[TimeControl "{base_ms/1000:.0f}+{inc_ms/1000:.2f}"]',
        ]
        if fen:
            pgn.append('[Variant "Chess960"]')
            pgn.append(f'[FEN "{fen}"]')
        pgn.append("")
        pgn.append(" ".join(moves) + f" {result}\n")
        pgn_entries.append("\n".join(pgn))

    with open(pgn_path, "w") as f:
        f.write("\n".join(pgn_entries))

    e_v2.quit()
    e_orig.quit()
    print(f"Final ({'Chess960' if chess960 else 'Standard'}): Eryndov-v2 +{v2_w} ={v2_d} -{v2_l} | Errors: {len(errors)} | PGN: {pgn_path}")
    for e in errors:
        print("  ERROR:", e)

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "standard"
    games = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    if mode == "standard":
        run_match(chess960=False, games=games, pgn_path="/tmp/match_standard.pgn")
    else:
        run_match(chess960=True, games=games, pgn_path="/tmp/match_chess960.pgn")
