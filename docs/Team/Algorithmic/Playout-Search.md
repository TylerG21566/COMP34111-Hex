# Playout search (no network)

The bot can play without a network, the way MoHex did before neural networks. It uses the same tree search as before (`Search.cpp`), with three changes:

1. **Random playouts.** To score a new position, the search fills the rest of the board with random moves and sees who connects. A full Hex board always has exactly one winner, so the result is checked once, at the end. One playout takes about a microsecond.
2. **Saving bridges.** During a playout, if the opponent plays into one of your bridges, you play the other gap. A side of the board counts as your stone, so edge templates are saved too.
3. **RAVE.** After each simulation, every move at a node shares the result if its player took that cell later in the simulation. This gives each move a rough value after only a few simulations. As a move gets its own visits, its own results take over.

The search gives a position a node only after it has had 4 visits (`expandAfter`). Without this, it would use about 2.8 GB of memory per move; with it, about 280 MB.

Move ratings (`PlayoutEvaluator::evaluate`) take the place of the policy head:

- Cells near the centre are preferred slightly.
- Cells next to a stone, and cells that make a bridge with your own stone, get twice the rating.
- Cells that save your broken bridge, or cut the opponent's broken bridge, get 20 times the rating.

## Use

`EVALUATOR = "playout"` in `agents/Dev/DevAgent.py` (the default on this branch). Then run `bash agents/Dev/build.sh` as usual.

In the arena and self-play programs, use `playout` in place of a weights file. To turn a part off, add `-nobridges`, `-norave` or `-nopriors`, for example `playout-norave`.

## Results

Speed: about 560,000 simulations per second on 8 threads (Apple laptop), so about 560,000 per move at 1 s per move.

Arena, 40 games at 10,000 simulations per move: the full version against each variant.

| Opponent | Full version's wins |
| --- | --- |
| `uniform` (no playouts, solver only) | 40 / 40 |
| `playout-nobridges` | 37 / 40 |
| `playout-norave` | 38 / 40 |
| `playout-nopriors` | 20 / 40 |

So saving bridges and RAVE each help a lot. The move ratings make no difference yet.

Changing these settings made no clear difference (all within noise, 40 games each): `cPuct` 0.25, 0.6 or 4 (default 1.5); `raveEquivalence` 300 or 3000 (default 1000); `expandAfter` 10 (default 4).

Real games through `Hex.py`, against the Python MCTS+RAVE bot in `agents/Group000`: won 7 of 7, as both player 1 and player 2.

## Next

- Move ratings that help: patterns learnt from games, as in MoHex.
- Pruning cells that cannot matter (dead and captured cells).
- An opening book: Red's first move, and when to swap.
- Time per move: the speed mark rewards fast moves. Check how much strength 0.25 s or 0.5 s per move costs.
