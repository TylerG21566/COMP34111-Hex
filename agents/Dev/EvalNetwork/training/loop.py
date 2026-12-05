"""The training loop: self-play -> train -> test -> promote, once per generation.

    bash agents/Dev/build_selfplay.sh                  (once, and after C++ changes)
    python3 loop.py runs/first --generations 20

Everything goes in the run folder, and running it again carries on where it
stopped. Generation 0 plays without a network. The run's best network is
best.bin: copy it to ../weights/best.bin for the bot to use it.
"""

import argparse
import csv
import shutil
import subprocess
import sys
import time
from pathlib import Path

DEV = Path(__file__).resolve().parents[2]
UNIFORM_SIMULATIONS = 1000  # generation 0: no network, so more simulations are cheap


def run(log, *command):
    """Runs a program with its output going to the log, and returns its stdout."""
    with open(log, "a") as out:
        print("$", *command, file=out, flush=True)
        result = subprocess.run([str(c) for c in command], stdout=subprocess.PIPE, stderr=out, text=True)
        out.write(result.stdout)
    if result.returncode:
        sys.exit(f"failed: {' '.join(map(str, command[:2]))} (see {log})")
    return result.stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", help="the run folder, e.g. runs/first")
    parser.add_argument("--generations", type=int, default=10)
    parser.add_argument("--games", type=int, default=200, help="self-play games per generation")
    parser.add_argument("--first-games", type=int, default=20000, help="games in generation 0")
    parser.add_argument("--simulations", type=int, default=400, help="per move, in a full search")
    parser.add_argument("--fast-simulations", type=int, default=80, help="per move, in a fast search")
    parser.add_argument("--full-fraction", type=float, default=0.25,
                        help="share of self-play moves with a full search (1: all)")
    parser.add_argument("--match-simulations", type=int, default=200,
                        help="per move, in the match against the best")
    parser.add_argument("--window", type=int, default=20000, help="train on the last WINDOW games")
    parser.add_argument("--match-games", type=int, default=60)
    parser.add_argument("--threshold", type=float, default=0.55, help="score needed to be promoted")
    parser.add_argument("--parallel", type=int, default=8, help="games at once")
    args = parser.parse_args()
    for program in ("selfplay", "arena"):
        if not (DEV / program).exists():
            sys.exit(f"{DEV / program} is missing: run bash agents/Dev/build_selfplay.sh")

    folder = Path(args.folder)
    (folder / "data").mkdir(parents=True, exist_ok=True)
    (folder / "nets").mkdir(exist_ok=True)
    log, output, best = folder / "log.csv", folder / "output.log", folder / "best.bin"
    rows = list(csv.DictReader(log.open())) if log.exists() else []

    for gen in range(len(rows), len(rows) + args.generations):
        start = time.monotonic()
        data, net = folder / "data" / f"gen{gen}.bin", folder / "nets" / f"gen{gen}"
        data.unlink(missing_ok=True)  # a generation that was stopped halfway is played again
        if gen == 0:
            games = args.first_games
            # Every move a full search: without a network, the policy targets are all it learns from
            run(output, DEV / "selfplay", "uniform", data, games, UNIFORM_SIMULATIONS, args.parallel, 1, 1)
        else:
            games = args.games
            run(output, DEV / "selfplay", best, data, games, args.simulations, args.parallel, gen + 1,
                args.full_fraction, args.fast_simulations)

        # The newest files that hold the window, and enough steps to see each new game about twice
        counts = [int(r["games"]) for r in rows] + [games]
        files, total = [], 0
        for g in range(gen, -1, -1):
            if total >= args.window:
                break
            files.insert(0, folder / "data" / f"gen{g}.bin")
            total += counts[g]
        epochs = 2 * games / min(total, args.window)
        init = ["--init", folder / "nets" / f"gen{gen - 1}.pt"] if gen > 0 else []
        run(output, sys.executable, Path(__file__).with_name("train.py"), *files, *init,
            "--window", args.window, "--epochs", f"{epochs:.3f}", "--seed", gen,
            "--out", net.with_suffix(".pt"), "--export", net.with_suffix(".bin"))

        if best.exists():
            wins, played = map(int, run(output, DEV / "arena", net.with_suffix(".bin"), best,
                                        args.match_games, args.match_simulations, args.parallel,
                                        gen).split()[-2:])
        else:
            wins, played = 0, 0  # the first network has nothing to beat
        promoted = played == 0 or wins / played >= args.threshold
        if promoted:
            shutil.copy(net.with_suffix(".bin"), best)

        rows.append({"generation": gen, "games": games, "score": f"{wins}/{played}",
                     "promoted": promoted, "minutes": f"{(time.monotonic() - start) / 60:.1f}"})
        with log.open("w", newline="") as f:
            writer = csv.DictWriter(f, rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        print(f"generation {gen}: {games} games, scored {wins}/{played} against the best, "
              f"{'promoted' if promoted else 'not promoted'} ({rows[-1]['minutes']} min)", flush=True)


if __name__ == "__main__":
    main()
