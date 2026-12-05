"""MoHex 2.0 (Benzene) as a player in Hex.py, to test our bots against.

MoHex is not ours and is never entered in marked games: it is only a strong
opponent. See README.md in this folder to build it.

MoHex talks GTP. Our cell (x, y) is its column letter y and row x + 1: Red is
its black, and both connect rows 1 and 11. Its swap is the same as the
engine's: the stone stays where it is and the players change colours.

Settings, as environment variables:
    MOHEX          the MoHex binary (default: benzene/ in this folder, then
                   ../tools/benzene next to the repository)
    MOHEX_TIME     seconds per move (default 1)
    MOHEX_THREADS  threads (default 8)
"""

import os
import subprocess
from pathlib import Path

from src.AgentBase import AgentBase
from src.Board import Board
from src.Colour import Colour
from src.Move import Move

HERE = Path(__file__).resolve().parent
CANDIDATES = [
    HERE / "benzene/build/src/mohex/mohex",
    HERE.parents[2] / "tools/benzene/build/src/mohex/mohex",
]
LETTERS = "abcdefghijk"


def find_mohex() -> Path:
    if "MOHEX" in os.environ:
        return Path(os.environ["MOHEX"])
    for path in CANDIDATES:
        if path.is_file():
            return path
    raise FileNotFoundError(
        "MoHex not found: build it (agents/MoHex/README.md) or set MOHEX to its binary."
    )


class MoHexAgent(AgentBase):
    def __init__(self, colour: Colour):
        super().__init__(colour)
        self.red = colour == Colour.RED  # our colour now: a swap changes it
        self.process = subprocess.Popen(
            [str(find_mohex())],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        seconds = os.environ.get("MOHEX_TIME", "1")
        threads = os.environ.get("MOHEX_THREADS", "8")
        for command in (
            "boardsize 11 11",
            "param_game allow_swap 1",
            f"param_mohex max_time {seconds}",
            f"param_mohex num_threads {threads}",
            "param_mohex ponder 0",
            "param_mohex use_parallel_solver 0",
        ):
            self._send(command)

    def __deepcopy__(self, memo):
        """Copies everything except the MoHex process, which cannot be copied."""
        result = self.__class__.__new__(self.__class__)
        memo[id(self)] = result
        result.__dict__ = {k: v for k, v in self.__dict__.items() if k != "process"}
        result.process = None
        return result

    def make_move(self, turn: int, board: Board, opp_move: Move | None) -> Move:
        if opp_move is not None:
            if opp_move.is_swap():
                # Only Blue can swap, on turn 2: we were Red, and now are Blue
                self._send("play w swap-pieces")
                self.red = False
            else:
                gtp = f"{LETTERS[opp_move.y]}{opp_move.x + 1}"
                self._send(f"play {'w' if self.red else 'b'} {gtp}")

        reply = self._send(f"genmove {'b' if self.red else 'w'}").lower()
        if reply == "swap-pieces":
            self.red = True
            return Move(-1, -1)
        if reply == "resign":
            # MoHex knows it has lost: play on in any empty cell
            for x in range(board.size):
                for y in range(board.size):
                    if board.tiles[x][y].colour is None:
                        self._send(f"play {'b' if self.red else 'w'} {LETTERS[y]}{x + 1}")
                        return Move(x, y)
        return Move(int(reply[1:]) - 1, LETTERS.index(reply[0]))

    def _send(self, command: str) -> str:
        self.process.stdin.write(command + "\n")
        self.process.stdin.flush()
        lines = []
        while (line := self.process.stdout.readline()) not in ("\n", ""):
            lines.append(line.strip())
        reply = " ".join(lines)
        if not reply.startswith("="):
            raise RuntimeError(f"MoHex: {command} -> {reply}")
        return reply[1:].strip()
