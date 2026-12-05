# Algorithmic bot

A C++ MCTS bot, run by the Python harness through `AlgorithmicAgent.py`.

Run these from the repository root (`COMP34111-Hex`).

## 1. Build

```bash
bash agents/Algorithmic/build.sh
```

Build again after every C++ change. Inside Docker, build there too: a Mac build does not run on Linux.

## 2. Play a game

```bash
python3 Hex.py -p1 "agents.Algorithmic.AlgorithmicAgent AlgorithmicAgent" -p2 "agents.DefaultAgents.NaiveAgent NaiveAgent"
```

Swap `-p1` and `-p2` to play as Blue. The bot scores positions with random playouts and RAVE, with no network: see [docs/Team/Algorithmic/Playout-Search.md](../../docs/Team/Algorithmic/Playout-Search.md).

## Optional: compare versions in the arena

```bash
bash agents/Algorithmic/build_arena.sh
agents/Algorithmic/arena playout playout-norave 40 10000 8 1
```

This plays 40 games between two versions of the bot, at 10,000 simulations per move, and prints the first one's score.

## Optional: play MoHex 2.0

Build MoHex from [Benzene](https://github.com/cgao3/benzene-vanilla-cmake) first. Then:

```bash
python3 agents/Algorithmic/TreeSearch/tests/vs_mohex.py <mohex binary> <benzene>/tournament/openings/11x11-book-1ply --games 20
```

This plays each opening twice, once with each bot as Red, at 1 s per move. Add `--record FOLDER` to save every move with both bots' estimates. Add `--swap` to start from an empty board with the swap rule on.
