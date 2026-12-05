# MoHex 2.0

MoHex 2.0, from the University of Alberta's [Benzene](https://github.com/cgao3/benzene-vanilla-cmake), as a player in `Hex.py`. It is a strong opponent to test our bots against; it is not ours, and is never entered in marked games.

Run these from the repository root (`COMP34111-Hex`).

## 1. Build

This needs cmake, Boost and Berkeley DB (`brew install cmake boost berkeley-db` on macOS). The script downloads Benzene into this folder and builds MoHex:

```bash
bash agents/Algorithmic/TreeSearch/patterns/build_mohex.sh agents/MoHex/benzene
```

If MoHex is built somewhere else, set `MOHEX` to its binary.

## 2. Play

```bash
python3 Hex.py -p1 "agents.Algorithmic.AlgorithmicAgent AlgorithmicAgent" -p2 "agents.MoHex.MoHexAgent MoHexAgent"
```

MoHex takes 1 second per move with 8 threads. Set `MOHEX_TIME` and `MOHEX_THREADS` to change these.

The swap rule is on, as in marked games. For many games with set openings and no swap, use `agents/Algorithmic/TreeSearch/tests/vs_mohex.py` (see `agents/Algorithmic/README.md`).
