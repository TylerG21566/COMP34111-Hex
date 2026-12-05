# Ways to improve the playout bot

These ideas come from a search of the papers on Hex programs, mainly the University of Alberta's MoHex and Benzene.

For each idea, the table gives:
- the gain reported in the papers, measured on their programs, not ours;
- our own estimate of the effort.

None has been tried on our bot yet, except where a section says so.

Where we are now:
- Against MoHex 2.0 we win 3 games of 20, at 1 s per move.
- We lose most games in the middle game (moves 15 to 40), long before either bot can prove the result.
- MoHex proves the result 15 to 25 moves before we do. See [Playout-Search.md](Playout-Search.md).

## Ranked by value for effort

| # | Idea | Reported gain | Effort |
| --- | --- | --- | --- |
| 1 | Time management | Go: 43% to 60% win rate. MoHex 2.0: +35 Elo for the "unstable" rule alone. | Hours |
| 2 | Learned pattern priors | MoHex 2.0: +175 Elo for patterns in the tree. About +250 Elo for the whole of MoHex 2.0. | 3 to 5 days |
| 3 | A proof-number (DFPN) solver alongside MCTS | +37 to +48 Elo | 2 to 4 days |
| 4 | Quick tuning: H-search sooner, automatic tuning (CLOP), last-good-reply playouts (LGRF) | CLOP: +46 Elo. LGRF: 62% to 66% win rate in Havannah. | Hours each |
| 5 | Stronger virtual connections: FastVC, and edge templates | +51 to +74 Elo, with the solver | 2 to 3 days |
| 6 | More pruning: vulnerable and dominated cells | MoHex's tree knowledge, all together, is worth about as much as doubling the simulations | 1 to 2 days |
| 7 | A swap table | Not measured | About 1 hour |
| 8 | An evaluation needing no training (resistance), or a small network trained once | The network beat MoHex 2.0 in 61% to 79% of games, at 13x13 | Days to a week |

## 1. Time management

At 1 s per move, a game uses only 30 to 60 s of the 5 minutes allowed. Give each move this much time:

`remaining time / (C + max(MaxPly − ply, 0))`

This gives most of the time to the middle game, which is where we lose.

Search longer in two cases:
- **Unstable:** the most visited move is not the move with the best value. Search for half as long again.
- **Behind:** the root's win rate is below 0.4.

**Trade-off:** the speed mark (25% of the bot mark) is based on the mean time per move. So more time means more strength but a lower speed mark.

- Huang, Coulom and Lin, "Time Management for Monte-Carlo Tree Search Applied to the Game of Go", TAAI 2010. https://www.remi-coulom.fr/Publications/TimeManagement.pdf

## 2. Learned pattern priors

Each candidate move is described by its local pattern: the 6 cells next to it, and the 6 cells a bridge away. Each pattern gets a weight.

The weights are fitted to the games of a strong player. Each move it played counts as a "win" for its pattern over the patterns of the other legal moves. This is a Bradley-Terry model, fitted by minorization-maximization (MM).

The weights then give each move's prior in the tree. They replace our hand-set ratings: centre, ×2 next to a stone, ×20 for saving a bridge.

This is the main thing MoHex 2.0 has that we don't, and it aims straight at middle-game play. It needs no generations: the games come from MoHex playing itself, and the fit takes minutes.

Warnings from the MoHex 2.0 paper:
- **Patterns in playouts:** using the patterns there helped only slightly, and made the simulations more than 2x slower.
- **The hand-set bridge pattern:** a hand-set "break bridge" pattern helped at 10,000 simulations but not at 100,000. Our ×20 bridge rating should be re-tested at full speed.

- Huang, Arneson, Hayward, Müller and Pawlewicz, "MoHex 2.0: a pattern-based MCTS Hex player", CG 2013. https://sites.ualberta.ca/~hayward/papers/m2.pdf
- Coulom, "Computing Elo Ratings of Move Patterns in the Game of Go", ICGA Journal 2007. https://www.remi-coulom.fr/Amsterdam2007/

## 3. A DFPN solver alongside MCTS

One thread runs a depth-first proof-number search to prove the root. It uses the same knowledge as the player: virtual connections, inferior cells and must-play. As soon as the root is proven, the bot plays the proven move.

MoHex usually knows the result by about move 35 of a 60-move game. Our recorded games show the same.

Hex positions never repeat, so a plain hash table of results is safe.

- Arneson, Hayward and Henderson, "Monte Carlo Tree Search in Hex", IEEE TCIAIG 2010. https://sites.ualberta.ca/~hayward/papers/mcts-hex.pdf
- Pawlewicz and Hayward, "Scalable Parallel DFPN Search", CG 2013. https://sites.ualberta.ca/~hayward/papers/pawlhayw.pdf
- Henderson, "Playing and Solving the Game of Hex", PhD thesis, Alberta 2010, chapter 5. https://sites.ualberta.ca/~hayward/theses/ph.pdf

## 4. Quick tuning

- **H-search sooner.** MoHex runs H-search at 400 visits. We use 1000 (`knowledgeAfter`).
- **CLOP.** It tunes parameters automatically by playing games. Our candidates:
  - `raveEquivalence` and `cPuct`;
  - the rating multipliers.
- **Exploration inside the UCT term.** MoHex 2.0 puts exploration inside the UCT part of its formula, so that exploration does not override RAVE.
- **Last-good-reply with forgetting (LGRF).** Playouts remember the winner's reply to each move, and forget it after a loss.

References:
- Coulom, "CLOP: Confident Local Optimization for Noisy Black-Box Parameter Tuning", ACG 2011. https://www.remi-coulom.fr/CLOP/
- Baier and Drake, "The Power of Forgetting: Improving the Last-Good-Reply Policy in Monte Carlo Go", IEEE TCIAIG 2010. https://ieeexplore.ieee.org/document/5620960
- Stankiewicz, Winands and Uiterwijk, "Monte-Carlo Tree Search Enhancements for Havannah", ACG 2011. https://dke.maastrichtuniversity.nl/m.winands/documents/StankiewiczACG2011.pdf
- Cazenave, "Generalized Rapid Action Value Estimation", IJCAI 2015. https://www.ijcai.org/Abstract/15/112 GRAVE replaces RAVE. It hasn't been tested on Hex, but it is worth trying.

## 5. Stronger virtual connections

**FastVC.** Replace our H-search caps (4 full and 8 semi connections per pair) with two rules:
- an OR rule that combines any number of semi connections;
- a rule that keeps a new connection only if it shrinks what the existing ones have in common.

**Edge templates.** Start H-search from edge templates, not only from adjacent cells.

**Overlap.** Let two connections overlap if they share only captured cells.

Watch out: if the number of connections is not capped, it can grow so large that the search gets too little time.

- Pawlewicz, Hayward, Henderson and Arneson, "Stronger Virtual Connections in Hex", IEEE TCIAIG 2015. https://sites.ualberta.ca/~hayward/papers/strongervcs.pdf
- Henderson, Arneson and Hayward, "Hex, Braids, the Crossing Rule, and XH-search", ACG 2009. https://sites.ualberta.ca/~hayward/papers/xhsearch.pdf

## 6. More pruning

We already prune two kinds of cell:
- **dead cells**, whose colour cannot change the winner;
- **captured pairs**, two cells one side can always get.

Three more kinds are known:
- **Vulnerable cells:** one opponent move would kill the cell.
- **Captured-reversible cells:** one opponent move would capture the cell.
- **Dominated cells:** another move is always at least as good.

Benzene finds these with about 250 local patterns.

These are easy to get wrong:
- **Two cells that kill each other** cannot both be pruned.
- **Cycles of domination** must keep one cell from each cycle.
- **Vulnerability** only applies to the player to move.
- **Captured-reversible cells** may only be pruned as an independent set.

- Björnsson, Hayward, Johanson and van Rijswijck, "Dead Cell Analysis in Hex and the Shannon Game", 2007. https://sites.ualberta.ca/~hayward/papers/bergeParis.pdf
- Henderson and Hayward, "Captured-Reversible Moves and Star-Domination in Hex", INTEGERS 2013. https://sites.ualberta.ca/~hayward/papers/revDom.pdf
- Fabiano and Hayward, "New Hex Patterns for Fill and Prune", ACG 2019. https://sites.ualberta.ca/~hayward/papers/new-hex-fillin.pdf These patterns gave only a small gain.
- Henderson, Arneson and Hayward, "Solving 8x8 Hex", IJCAI 2009. https://sites.ualberta.ca/~hayward/papers/solve8.pdf This paper covers decompositions, which mostly help a solver.

## 7. Swap table

Benzene's `share/swap-moves.txt` lists the 98 first moves it swaps on 11x11. To use it, we would map its coordinates to ours.

A one-day opening book gave MoHex +85 Elo on 9x9. But the book helped only the program that built it.

Benzene is LGPL-3.0, so check the coursework rules before copying any of its files, including its pattern weights.

## 8. Evaluation without heavy training

**Resistance.** Treat the board as an electrical circuit, with virtual connections as wires. The evaluation is the ratio of the two sides' resistances. It needs no training, and takes about 0.1 to 1 ms per position.

On its own it is often misleading. Blend it with the playout results instead, using **implicit minimax backups**: each node also keeps a minimax value of the evaluation, and selection mixes the two.

- Anshelevich, "A hierarchical approach to computer Hex", Artificial Intelligence 2002. https://www.cs.auckland.ac.nz/courses/compsci767s2c/resources/VAnshelevich-ARTINT.pdf
- Lanctot, Winands, Pepels and Sturtevant, "Monte Carlo Tree Search with Heuristic Evaluations using Implicit Minimax Backups", CIG 2014. https://arxiv.org/abs/1406.0486
- van Rijswijck, "Are Bees Better than Fruitflies?", 2000. https://doi.org/10.1007/3-540-45486-1_2 This describes two-distance, a cheaper alternative to resistance.

**A small supervised network.** This is a network used only for priors, trained once on MoHex games, not over generations.

In the paper:
- The network was 8 layers with 128 filters, and trained in under 2 days on one GPU.
- At 13x13 it beat MoHex 2.0 in 61% to 79% of games.

A slimmer version on 11x11 should take under 1 ms per position on a CPU. That is our estimate, not a measured figure.

- Gao, Hayward and Müller, "Move Prediction Using Deep Convolutional Neural Networks in Hex", IEEE Transactions on Games 2017. https://sites.ualberta.ca/~hayward/papers/movepredhex.pdf

Avoid NeuroHex (deep Q-learning). After two weeks of training it won only 2% to 20% of games against MoHex 2.0.

## Suggested order

1. Ideas 1 and 4. These are quick, and the arena measures them.
2. Idea 2, the largest gain.
3. Idea 3.
4. Ideas 5 and 6, which add the most to the solver.
