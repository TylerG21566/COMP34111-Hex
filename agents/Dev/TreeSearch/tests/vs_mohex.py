"""Plays our C++ bot against MoHex 2.0 (Benzene) and prints our score.

    python3 vs_mohex.py <mohex binary> <openings file> [--games N] [--time 1] [--threads 8]
                        [--record FOLDER]
    python3 vs_mohex.py <mohex binary> --swap [--games 20] ...

Without --swap, each opening (a list of first moves such as "c2", one per line,
as in Benzene's tournament/openings/11x11-book-1ply) is played twice: once with
each bot as Red. There is no swap, so that the pairs are fair; the bot's own
opening and swap rules are skipped (it is told the turn is at least 3).

With --swap, games start from an empty board and the swap rule is on, as in
marked games: each bot chooses its own first move and whether to swap. The
bots take turns to move first.

Our cell (x, y) is MoHex's column letter y, row x + 1: Red is MoHex's black,
and both connect rows 1 and 11. MoHex's swap is the same as the engine's: the
stone stays where it is and the players change colours.

With --record, each game is saved as FOLDER/gameN.json: every move, with our
bot's value and simulations, and MoHex's win estimate, playouts, expected line
of play and full log.
"""

import argparse
import json
import re
import tempfile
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


class Log:
    """A program's stderr, in a temporary file, read a move at a time."""

    def __init__(self):
        self.file = tempfile.TemporaryFile("w+")
        self.read = 0

    def new_text(self):
        self.file.flush()
        self.file.seek(self.read)
        text = self.file.read()
        self.read = self.file.tell()
        return text


class MoHex:
    def __init__(self, binary, seconds, threads, swap):
        self.log = Log()
        self.process = subprocess.Popen([binary], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=self.log.file, text=True)
        for command in ("boardsize 11 11", f"param_game allow_swap {int(swap)}",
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
        self.log = Log()
        self.process = subprocess.Popen([binary, "R", str(N), evaluator], stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, stderr=self.log.file, text=True)

    def move(self, board, turn, command, last):
        """Our bot's move: a cell, or None if it swaps. `last` is the opponent's last move, or None."""
        rows = ",".join("".join("0RB"[board[x * N + y]] for y in range(N)) for x in range(N))
        moved = "" if last is None else f"{last // N},{last % N}"
        self.process.stdin.write(f"{command};{moved};{rows};{turn};\n")
        self.process.stdin.flush()
        x, y = map(int, self.process.stdout.readline().split(","))
        return None if (x, y) == (-1, -1) else x * N + y

    def close(self):
        self.process.stdin.close()
        self.process.wait()


def last_number(pattern, text):
    found = re.findall(pattern, text)
    return float(found[-1]) if found else None


def play(args, opening, we_are_red, record=None):
    """Plays one game; `we_are_red` says who starts as Red. Returns a dict:
    won, swapped_by (None, "ours" or "mohex"), and each side's [seconds, moves].
    Appends each move to `record`, a list, if given."""
    mohex = MoHex(args.mohex, args.time, args.threads, args.swap)
    ours = OurBot(args.bot, args.evaluator)
    board, colour, turn = [0] * (N * N), 1, 1
    clock = {"ours": [0.0, 0], "mohex": [0.0, 0]}
    result = {"won": None, "swapped_by": None, "clock": clock}
    command = "START"  # the message type our bot gets next
    last = None  # the last stone played
    mohex.log.new_text()  # skip its start-up messages
    try:
        for text in opening:
            cell = from_gtp(text)
            mohex.send(f"play {'bw'[colour - 1]} {text}")
            board[cell], colour, turn, command, last = colour, 3 - colour, turn + 1, "CHANGE", cell
        while True:
            our_turn = (colour == 1) == we_are_red
            start = time.monotonic()
            if our_turn:
                cell = ours.move(board, turn if args.swap else max(turn, 3), command, last)
                mohex.send(f"play {'bw'[colour - 1]} {'swap-pieces' if cell is None else to_gtp(cell)}")
            else:
                reply = mohex.send(f"genmove {'bw'[colour - 1]}").lower()
                if reply == "resign":
                    result["won"] = True
                    return result
                cell = None if reply == "swap-pieces" else from_gtp(reply)
            seconds = time.monotonic() - start
            side = clock["ours" if our_turn else "mohex"]
            side[0] += seconds
            side[1] += 1
            if record is not None:
                entry = {"turn": turn, "player": "ours" if our_turn else "mohex",
                         "colour": "RB"[colour - 1], "seconds": round(seconds, 3),
                         "move": "swap" if cell is None else to_gtp(cell)}
                if our_turn:
                    text = ours.log.new_text()
                    entry["our_value"] = last_number(r"value (-?[\d.e-]+)", text)
                    entry["our_simulations"] = last_number(r"(\d+) simulations", text)
                else:
                    text = mohex.log.new_text()
                    entry["mohex_score"] = last_number(r"\nScore\s+([\d.]+)", text)
                    entry["mohex_playouts"] = last_number(r"\nCount\s+(\d+)", text)
                    sequence = re.findall(r"\nSequence\s+(.*)", text)
                    entry["mohex_line"] = sequence[-1].strip() if sequence else None
                    entry["mohex_log"] = text
                record.append(entry)
            who = "we" if our_turn else "MoHex"
            if cell is None:
                # A swap: the stone stays, the players change colours, and
                # Blue (the first player) moves next
                if not args.swap or turn != 2:
                    raise RuntimeError(f"{who} swapped on turn {turn}")
                we_are_red = not we_are_red
                result["swapped_by"] = "ours" if our_turn else "mohex"
                turn += 1
                command = "SWAP" if not our_turn else "CHANGE"
                continue
            if board[cell]:
                raise RuntimeError(f"{who} played on a full cell {to_gtp(cell)}")
            board[cell] = colour
            last = cell
            if wins(board, cell):
                if mohex.send("final_score") != ("B+" if colour == 1 else "W+"):
                    raise RuntimeError("MoHex disagrees about who won")
                result["won"] = our_turn
                return result
            colour, turn, command = 3 - colour, turn + 1, "CHANGE"
    finally:
        mohex.close()
        ours.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mohex")
    parser.add_argument("openings", nargs="?", help="not needed with --swap")
    parser.add_argument("--swap", action="store_true", help="empty board, swap rule on")
    parser.add_argument("--games", type=int, help="stop after this many games")
    parser.add_argument("--time", type=float, default=1.0, help="MoHex's seconds per move")
    parser.add_argument("--threads", type=int, default=8, help="MoHex's threads")
    parser.add_argument("--bot", default=str(DEV / "cpp_agent"))
    parser.add_argument("--evaluator", default="playout")
    parser.add_argument("--record", type=Path, help="save each game to this folder")
    args = parser.parse_args()
    if args.record:
        args.record.mkdir(parents=True, exist_ok=True)
    if args.swap:
        games = [([], i % 2 == 0) for i in range(args.games or 20)]
    elif args.openings:
        openings = [line.split() for line in Path(args.openings).read_text().splitlines() if line.strip()]
        games = [(o, red) for o in openings for red in (True, False)][: args.games]
    else:
        parser.error("give an openings file, or --swap")

    won, totals = 0, [0.0, 0, 0.0, 0]
    for i, (opening, we_are_red) in enumerate(games, 1):
        record = [] if args.record else None
        result = play(args, opening, we_are_red, record)
        won += result["won"]
        if args.record:
            game = {"opening": opening, "we_were": "Red" if we_are_red else "Blue",
                    "swapped_by": result["swapped_by"], "we_won": result["won"], "moves": record}
            (args.record / f"game{i}.json").write_text(json.dumps(game, indent=1))
        totals = [a + b for a, b in zip(totals, result["clock"]["ours"] + result["clock"]["mohex"])]
        if args.swap:
            start = f"we moved {'first' if we_are_red else 'second'}"
            swap = {None: "no swap", "ours": "we swapped", "mohex": "MoHex swapped"}[result["swapped_by"]]
            what = f"{start}, {swap}"
        else:
            what = f"opening {' '.join(opening)}, we were {'Red' if we_are_red else 'Blue'}"
        print(f"game {i}/{len(games)}: {what}, {'won' if result['won'] else 'lost'} "
              f"(total {won}/{i})", flush=True)
    print(f"score {won} {len(games)}; seconds per move: ours {totals[0] / max(totals[1], 1):.2f}, "
          f"MoHex {totals[2] / max(totals[3], 1):.2f}")


if __name__ == "__main__":
    main()
