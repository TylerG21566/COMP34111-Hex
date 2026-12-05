# Playout search (no network)

The bot can play without a network, the way MoHex did before neural networks. It uses the same tree search as before (`Search.cpp`), with three changes:

1. **Random playouts.** To score a new position, the search fills the rest of the board with random moves and sees who connects. A full Hex board always has exactly one winner, so the result is checked once, at the end. One playout takes about a microsecond.
2. **Saving bridges.** During a playout, if the opponent plays into one of your bridges, you play the other gap. A side of the board counts as your stone, so edge templates are saved too.
3. **RAVE.** After each simulation, every move at a node shares the result if its player took that cell later in the simulation. This gives each move a rough value after only a few simulations. As a move gets its own visits, its own results take over.

The search gives a position a node only after it has had 4 visits (`expandAfter`). Without this, it would use about 2.8 GB of memory per move; with it, about 280 MB.

Move ratings (`PlayoutEvaluator::evaluate`) guide which moves the search tries first:

- Cells near the centre are preferred slightly.
- Cells next to a stone, and cells that make a bridge with your own stone, get twice the rating.
- Cells that save your broken bridge, or cut the opponent's broken bridge, get 20 times the rating.

## Knowledge: proving and pruning

Playouts only estimate. Four pieces of Hex knowledge let the search prove results and skip bad moves. All four are sound: when they say a position is won, it is. Each was checked against an exact solver on thousands of small positions.

1. **Bridge chains** (`game/Connections.h`). A side is connected if a chain of its groups joins its two sides, with every link solid, or with two empty cells the opponent cannot both take (a bridge, or a two-cell edge template), and no cell used twice. Checked at every new position in the tree: about 0.5 µs.
2. **Must-play** (`mustPlay` in the same file). For every cell where an opponent stone would give the opponent a bridge chain, the side to move must play in that threat's cells. The search only tries cells common to all threats. If none are common, the position is lost.
3. **H-search** (`game/HSearch.h`). Anshelevich's method: it builds connections between cells, groups and sides from two rules.
   - AND joins two connections end to end.
   - OR combines two-way threats.

   It finds much more than bridge chains, for example the ziggurat (the third-row edge template), but takes about 0.5 ms per call. So it runs at the root, and once at any position whose move has had 1,000 visits (`knowledgeAfter`). Moves outside its must-play are marked as losses.
4. **Inferior cells** (`game/Inferior.h`).
   - A cell is **dead** if its colour can never change the winner. This is checked from its six neighbours.
   - Two empty cells are **captured** by a colour if, whichever one the opponent takes, the colour takes the other and the opponent's stone is dead. An example is the two cells between a second-row stone and its own side.

   Before looking at a position, the search fills these cells in. Dead cells get any colour; captured cells get their owner's. It never searches moves into them, and the fill-in can finish a chain early. About 1 µs per position; it costs about 10% of the simulations.

`SearchConfig::connections` turns 1–3 off, and `SearchConfig::inferior` turns 4 off.

## Learned move ratings

The move ratings are learned from MoHex's games, not set by hand (`evaluation/Patterns.h`). Each move is described by three features:
- its shape: the 12 cells round it, or the 6 next to it if that 12-cell shape is rare;
- where the opponent's last move was;
- how far it is from the sides.

Each feature value has a weight. A move's rating is the product of its weights.

The weights are fitted to MoHex's choices by Coulom's minorization-maximization (2007), as in MoHex 2.0. To train them:

1. Make games: `python3 TreeSearch/patterns/mohex_games.py <mohex> TreeSearch/patterns/data/mohex_games.jsonl --games N`. Each game starts with two random moves, and the rest are MoHex's own moves at 0.5 s per move.
2. Fit the weights: `TreeSearch/patterns/train.cpp`. It writes `bot/src/evaluation/PatternWeights.cpp`, and its comment gives the build command.

From 195 games, the learned ratings rate MoHex's move highest 41% of the time on held-back games. The hand-set ratings manage 8%. Use `playout-handset` for the old ratings.

## Use

The bot always uses playouts: run `bash agents/Algorithmic/build.sh` as usual.

In the arena (`bash agents/Algorithmic/build_arena.sh`), name the versions to compare: `playout`, or `uniform` for no playouts. To turn a part off, add `-nobridges`, `-norave` or `-nopriors`, for example `playout-norave`.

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

Knowledge, in self-play (each version against the same bot without it). None of these is clearly stronger on its own, because self-play games are rarely decided by what the knowledge finds:

| Version | Score |
| --- | --- |
| Bridge chains | 27 / 60 and 28 / 60 |
| Bridge chains + must-play | 27 / 60 and 33 / 60 |
| Inferior cells (300 ms per move) | 54 / 100 |

### Against MoHex 2.0

MoHex 2.0 (Benzene) is a strong program that won computer Hex olympiads. The match settings:

- 1 s per move for both bots, 8 threads each.
- No swap.
- The first move is taken from Benzene's 1-move openings (`11x11-book-1ply`). Each opening is played twice, once with each bot as Red.

Run it with `TreeSearch/tests/vs_mohex.py`.

| Version | Score |
| --- | --- |
| Playouts only | 2 / 20 |
| + bridge chains, must-play, H-search | 1 / 13 (stopped early) |
| + inferior cells | 3 / 20 |
| + learned move ratings (from 195 MoHex games) | 8 / 20 |
| The same, with no prior (every move rated the same) | 0 / 20 |

Recorded games show how much later we see a result than MoHex does. MoHex proves the result 15–25 moves before we do. Most games are lost in the middle game, before either bot can prove anything.

## Next

- Move ratings that help: patterns learnt from games, as in MoHex.
- More inferior cells: vulnerable and dominated cells, from larger patterns.
- More time for the middle game: moves 15–40 decide most games against MoHex.
- An opening book: Red's first move, and when to swap.
- Time per move: the speed mark rewards fast moves. Check how much strength 0.25 s or 0.5 s per move costs.
