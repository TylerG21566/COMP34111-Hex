"""Plays our C++ bot against MoHex 2.0 (Benzene) and prints our score.

    python3 vs_mohex.py <mohex binary> <openings file> [--games N] [--time 1] [--threads 8]

Each opening (a list of first moves such as "c2", one per line, as in Benzene's
tournament/openings/11x11-book-1ply) is played twice: once with each bot as
Red. There is no swap, so that the pairs are fair; the bot's own opening and
swap rules are skipped (it is told the turn is at least 3).

Our cell (x, y) is MoHex's column letter y, row x + 1: Red is MoHex's black,
and both connect rows 1 and 11.
"""

import argparse
import os
import subprocess
import time
from pathlib import Path

N = 11
DEV = Path(__file__).resolve().parents[2]
LETTERS = "abcdefghijk"


def to_gtp(cell):
    return f"{LETTERS[cell % N]}{cell // N + 1}"


def from_gtp(text):
    return (int(text[1:]) - 1) * N + LETTERS.index(text[0])


def wins(board, cell):
    """Whether the stone just played at `cell` connects its colour's sides."""
    colour, stack, seen = board[cell], [cell], {cell}
    ends = set()
    while stack:
        c = stack.pop()
        x, y = divmod(c, N)
        ends.add(("start" if (x if colour == 1 else y) == 0 else None))
        ends.add(("end" if (x if colour == 1 else y) == N - 1 else None))
        for dx, dy in ((0, -1), (0, 1), (-1, 0), (-1, 1), (1, -1), (1, 0)):
            nx, ny = x + dx, y + dy
            n = nx * N + ny
            if 0 <= nx < N and 0 <= ny < N and n not in seen and board[n] == colour:
                seen.add(n)
                stack.append(n)
    return {"start", "end"} <= ends


class MoHex:
    def __init__(self, binary, seconds, threads):
        self.process = subprocess.Popen([binary], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=subprocess.DEVNULL, text=True)
        for command in ("boardsize 11 11", "param_game allow_swap 0",
                        f"param_mohex max_time {seconds}", f"param_mohex num_threads {threads}",
                        "param_mohex ponder 0", "param_mohex use_parallel_solver 0"):
            self.send(command)

    def send(self, command):
        self.process.stdin.write(command + "\n")
        self.process.stdin.flush()
        lines = []
        while (line := self.process.stdout.readline()) not in ("\n", ""):
            lines.append(line.strip())
        reply = " ".join(lines)
        if not reply.startswith("="):
            raise RuntimeError(f"MoHex: {command} -> {reply}")
        return reply[1:].strip()

    def close(self):
        self.process.stdin.close()
        self.process.wait()


class OurBot:
    def __init__(self, binary, evaluator):
        self.process = subprocess.Popen([binary, "R", str(N), evaluator], stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                                        env={**os.environ, "OMP_NUM_THREADS": "1"})

    def move(self, board, turn):
        rows = ",".join("".join("0RB"[board[x * N + y]] for y in range(N)) for x in range(N))
        self.process.stdin.write(f"CHANGE;;{rows};{max(turn, 3)};\n")
        self.process.stdin.flush()
        x, y = map(int, self.process.stdout.readline().split(","))
        return x * N + y

    def close(self):
        self.process.stdin.close()
        self.process.wait()


def play(args, opening, we_are_red):
    """Returns (we won, our seconds, our moves, MoHex seconds, MoHex moves)."""
    mohex, ours = MoHex(args.mohex, args.time, args.threads), OurBot(args.bot, args.evaluator)
    board, colour, turn = [0] * (N * N), 1, 1
    clock = {"ours": [0.0, 0], "mohex": [0.0, 0]}
    try:
        for text in opening:
            cell = from_gtp(text)
            mohex.send(f"play {'bw'[colour - 1]} {text}")
            board[cell], colour, turn = colour, 3 - colour, turn + 1
        while True:
            our_turn = (colour == 1) == we_are_red
            start = time.monotonic()
            if our_turn:
                cell = ours.move(board, turn)
                mohex.send(f"play {'bw'[colour - 1]} {to_gtp(cell)}")
            else:
                reply = mohex.send(f"genmove {'bw'[colour - 1]}").lower()
                if reply == "resign":
                    return (True, *clock["ours"], *clock["mohex"])
                cell = from_gtp(reply)
            side = clock["ours" if our_turn else "mohex"]
            side[0] += time.monotonic() - start
            side[1] += 1
            if board[cell]:
                raise RuntimeError(f"{'we' if our_turn else 'MoHex'} played on a full cell {to_gtp(cell)}")
            board[cell] = colour
            if wins(board, cell):
                if mohex.send("final_score") != ("B+" if colour == 1 else "W+"):
                    raise RuntimeError("MoHex disagrees about who won")
                return (our_turn, *clock["ours"], *clock["mohex"])
            colour, turn = 3 - colour, turn + 1
    finally:
        mohex.close()
        ours.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mohex")
    parser.add_argument("openings")
    parser.add_argument("--games", type=int, help="stop after this many games")
    parser.add_argument("--time", type=float, default=1.0, help="MoHex's seconds per move")
    parser.add_argument("--threads", type=int, default=8, help="MoHex's threads")
    parser.add_argument("--bot", default=str(DEV / "cpp_agent"))
    parser.add_argument("--evaluator", default="playout")
    args = parser.parse_args()

    openings = [line.split() for line in Path(args.openings).read_text().splitlines() if line.strip()]
    games = [(o, red) for o in openings for red in (True, False)][: args.games]
    won, totals = 0, [0.0, 0, 0.0, 0]
    for i, (opening, we_are_red) in enumerate(games, 1):
        result = play(args, opening, we_are_red)
        won += result[0]
        totals = [a + b for a, b in zip(totals, result[1:])]
        print(f"game {i}/{len(games)}: opening {' '.join(opening)}, we were "
              f"{'Red' if we_are_red else 'Blue'}, {'won' if result[0] else 'lost'} "
              f"(total {won}/{i})", flush=True)
    print(f"score {won} {len(games)}; seconds per move: ours {totals[0] / max(totals[1], 1):.2f}, "
          f"MoHex {totals[2] / max(totals[3], 1):.2f}")


if __name__ == "__main__":
    main()
