"""Generates games of MoHex 2.0 playing itself, to learn move patterns from.

    python3 mohex_games.py <mohex binary> <output file> [--games 4000] [--processes 12]
                           [--time 0.5]

Each game starts with two random moves, so that the games differ; the rest
are MoHex's own moves, with no swap. Each finished game is appended to the
output file as one JSON line, so the run can be stopped and started again:

    {"opening": 2, "moves": ["c3", "h7", ...], "winner": "b"}

"opening" is how many of the moves were random. Cells are MoHex's: column
letter then row, black (our Red) connects rows 1 and 11.
"""

import argparse
import json
import random
import subprocess
import threading
from pathlib import Path

N = 11
LETTERS = "abcdefghijk"


class MoHex:
    def __init__(self, binary, seconds):
        self.process = subprocess.Popen([binary], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=subprocess.DEVNULL, text=True)
        for command in ("boardsize 11 11", "param_game allow_swap 0", f"param_mohex max_time {seconds}",
                        "param_mohex num_threads 1", "param_mohex ponder 0",
                        "param_mohex max_memory 400000000", "param_mohex use_parallel_solver 0"):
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


def play(mohex, rng):
    """One game: returns its record."""
    mohex.send("clear_board")
    cells = [f"{LETTERS[y]}{x + 1}" for x in range(N) for y in range(N)]
    moves = rng.sample(cells, 2)
    for colour, move in zip("bw", moves):
        mohex.send(f"play {colour} {move}")
    colour = "b"
    while True:
        reply = mohex.send(f"genmove {colour}").lower()
        if reply == "resign":
            winner = "w" if colour == "b" else "b"
            break
        moves.append(reply)
        score = mohex.send("final_score")  # "B+", "W+" or "0" while the game goes on
        if score in ("B+", "W+"):
            winner = score[0].lower()
            break
        colour = "w" if colour == "b" else "b"
    return {"opening": 2, "moves": moves, "winner": winner}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mohex")
    parser.add_argument("output", type=Path)
    parser.add_argument("--games", type=int, default=4000, help="stop when the file has this many")
    parser.add_argument("--processes", type=int, default=12)
    parser.add_argument("--time", type=float, default=0.5, help="MoHex's seconds per move")
    args = parser.parse_args()

    done = len(args.output.read_text().splitlines()) if args.output.exists() else 0
    lock = threading.Lock()
    state = {"done": done, "started": done}

    def worker(seed):
        rng = random.Random(seed)
        mohex = MoHex(args.mohex, args.time)
        try:
            while True:
                with lock:
                    if state["started"] >= args.games:
                        return
                    state["started"] += 1
                record = play(mohex, rng)
                with lock:
                    with args.output.open("a") as out:
                        out.write(json.dumps(record) + "\n")
                    state["done"] += 1
                    print(f"game {state['done']}/{args.games}: {len(record['moves'])} moves, "
                          f"{record['winner']} won", flush=True)
        finally:
            mohex.close()

    seeds = random.Random(done).sample(range(1 << 30), args.processes)
    threads = [threading.Thread(target=worker, args=(s,)) for s in seeds]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


if __name__ == "__main__":
    main()
