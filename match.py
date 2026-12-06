"""Plays a match between two bots through Hex.py, as in marked games, and
prints the score.

    python3 match.py <bot 1> <bot 2> [--games 20] [--logs FOLDER] [--seed 1]

Each bot makes every decision itself: its first move, whether to swap, and
every move after. Games start from an empty board with the swap rule on, and
the bots take turns to move first (bot 1 in odd-numbered games).

A bot is one of these short names, or any agent as Hex.py takes it
("agents.GroupX.File ClassName"):
"""

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BOTS = {
    "nn": "agents.Dev.DevAgent DevAgent",
    "algo": "agents.Algorithmic.AlgorithmicAgent AlgorithmicAgent",
    "mohex": "agents.MoHex.MoHexAgent MoHexAgent",
    "group000": "agents.Group000.MCTSAgent MCTSAgent",
    "naive": "agents.DefaultAgents.NaiveAgent NaiveAgent",
}
__doc__ += "".join(f"    {name:<9} {spec}\n" for name, spec in BOTS.items())

MOVE = re.compile(r"^\d+,([^,]+),(RED|BLUE)(.*),\d+$")


def play(first, second, seed, log):
    """Plays one game; `first` and `second` are (name, agent spec) in move
    order. Returns a dict: winner, status, swapped, moves, the winner's colour
    and each bot's seconds."""
    command = [sys.executable, "Hex.py", "-p1", first[1], "-p1Name", first[0],
               "-p2", second[1], "-p2Name", second[0], "--seed", str(seed)]
    text = subprocess.run(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True).stdout
    if log:
        log.write_text(text)

    game = {"winner": None, "status": "NO RESULT", "swapped": False, "moves": 0,
            "colour": None, "seconds": {}}
    colours = {}
    for line in text.splitlines():
        if match := MOVE.match(line):
            name, colour, rest = match.groups()
            game["moves"] += 1
            colours[name] = colour
            game["swapped"] |= rest.startswith("SWAP")
        elif line.startswith("winner,"):
            _, game["winner"], game["status"] = line.split(",")
        elif (parts := line.split(",")) and len(parts) == 2 and parts[0] in (first[0], second[0]):
            game["seconds"][parts[0]] = int(parts[1]) / 1e9
    # A bot that swapped plays the other colour from then on: its last move shows it
    game["colour"] = colours.get(game["winner"])
    return game


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bot1")
    parser.add_argument("bot2")
    parser.add_argument("--games", type=int, default=20)
    parser.add_argument("--logs", type=Path, help="save each game's full output to this folder")
    parser.add_argument("--seed", type=int, default=1, help="game i uses seed + i (for Python agents)")
    args = parser.parse_args()

    names = [args.bot1, args.bot2]
    if names[0] == names[1]:
        names = [names[0] + "-1", names[1] + "-2"]  # Hex.py needs two different names
    specs = [BOTS.get(b, b) for b in (args.bot1, args.bot2)]
    bots = list(zip(names, specs))
    if args.logs:
        args.logs.mkdir(parents=True, exist_ok=True)

    wins = {n: 0 for n in names}
    first_wins = {n: [0, 0] for n in names}  # [won, played] when moving first
    colour_wins = {n: {"RED": 0, "BLUE": 0} for n in names}
    seconds = {n: 0.0 for n in names}
    problems = []
    for i in range(1, args.games + 1):
        first, second = bots if i % 2 else bots[::-1]
        log = args.logs / f"game{i}.log" if args.logs else None
        game = play(first, second, args.seed + i, log)

        first_wins[first[0]][1] += 1
        for name in names:
            seconds[name] += game["seconds"].get(name, 0.0)
        if game["winner"] in wins:
            wins[game["winner"]] += 1
            first_wins[first[0]][0] += game["winner"] == first[0]
            if game["colour"]:
                colour_wins[game["winner"]][game["colour"]] += 1
        if game["status"] != "WIN":
            problems.append(f"game {i}: {game['status']} (winner {game['winner']})")

        times = ", ".join(f"{n} {game['seconds'].get(n, 0):.1f} s" for n in names)
        score = " - ".join(f"{n} {wins[n]}" for n in names)
        print(f"game {i:>2}: {first[0]} first, {'swap' if game['swapped'] else 'no swap'}, "
              f"{game['moves']} moves, winner {game['winner']} as {(game['colour'] or '?').lower()} "
              f"({game['status'].lower()}); {times}  [{score}]", flush=True)

    played = args.games
    print(f"\n{' - '.join(f'{n} {wins[n]}' for n in names)} over {played} games")
    for n in names:
        won_first, games_first = first_wins[n]
        other = [m for m in names if m != n][0]
        won_second = wins[n] - won_first
        games_second = first_wins[other][1]
        print(f"  {n}: {won_first}/{games_first} moving first, {won_second}/{games_second} moving second; "
              f"{colour_wins[n]['RED']} as red, {colour_wins[n]['BLUE']} as blue; "
              f"{seconds[n] / played:.1f} s thinking per game")
    for problem in problems:
        print("  " + problem)


if __name__ == "__main__":
    main()
