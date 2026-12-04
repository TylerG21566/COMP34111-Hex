# Our journey

This is a short history of how the bot got to where it is. Details are in [Playout-Search.md](Algorithmic/Playout-Search.md) and [Improvement-Ideas.md](Algorithmic/Improvement-Ideas.md).

## 1. AlphaGo: a network to guide the search (late November)

We started from the AlphaGo idea: MCTS, with a neural network to judge positions and suggest moves.

The C++ search came first. Until a network was ready, a random number stood in for the network's judgement.

Then we added a small fully connected network, built in PyTorch, and exported its weights so the C++ bot could read them. We also made the search multithreaded.

## 2. AlphaZero: learning by playing itself (1–2 December)

Next we moved to AlphaZero's method: one network with two outputs (a move rating and a position value), trained only on games the bot plays against itself.

What we built:
- **The network:** a small residual convolutional network. We wrote our own C++ code to run it, which was about 11× faster than our first version.
- **Self-play:** the bot plays itself to make training games, with an arena in C++ to compare versions.
- **Training:** a training loop whose games take the swap rule into account.
- **The KataGo paper:** we studied it for ways to need less compute.

## 3. The problem: too much training (3 December)

Our professor pointed out that this approach needs many generations of self-play and a lot of compute to get strong.

Our own plan agreed. It estimated about a week of training on CPUs, for a network far smaller than the ones in the papers. KataHex, for comparison, took months on 2 GPUs. We had days.

So we removed the network code and looked for an approach that needs no training.

## 4. A MoHex-style bot with no network (3 December)

We rebuilt the bot the way MoHex, a strong Hex program from the University of Alberta, worked before neural networks. We kept the same tree search, and changed three things:

1. **Random playouts.** To judge a new position, the bot fills the rest of the board at random and sees who connects.
2. **Saving bridges.** In a playout, if the opponent plays into one of your bridges, you play the other gap.
3. **RAVE.** Results from playouts are shared between moves that were played at any point in them.

The bot also rates moves with hand-set rules: near the centre, next to a stone, making or saving a bridge.

Results, at 10,000 simulations per move:
- **Against a version with no playouts:** it won 40 of 40.
- **Each part matters:** it won 37 of 40 against a version without saving bridges, and 38 of 40 against a version without RAVE.
- **The hand-set ratings didn't help:** 20 of 40 against a version without them.
- **The Python MCTS bot from the course (Group000):** it won 7 of 7.

To measure real strength, we built MoHex 2.0 and played it. The setup:
- 1 second per move, and 8 threads each.
- 10 openings, each played once as Red and once as Blue.
- No swap rule.

Recorded games showed why we lose. We are outplayed in the middle game, and MoHex knows the result 15 to 25 moves before we do.

## 5. Adding Hex knowledge

| What we added | What it does | Against MoHex (20 games) |
| --- | --- | --- |
| Playouts only | The starting point | 2 / 20 |
| Bridge chains and must-play | Spots won positions early, and only searches moves that stop the opponent's threats | Not tested against MoHex; even in self-play |
| H-search | Finds many more virtual connections, such as edge templates | 1 / 13 (stopped early) |
| Inferior cells | Fills in dead and captured cells, and never searches them | 3 / 20 |

Each piece was checked against an exact solver on thousands of small positions, and never got a result wrong.

The bot now sees results sooner. But these pieces didn't change the middle game, which is where the games were being lost. The wins also moved between openings from run to run, so 2 or 3 wins in 20 is mostly noise.

To decide what to try next, we searched the research papers; [Improvement-Ideas.md](Algorithmic/Improvement-Ideas.md) lists the results. Learned move patterns stood out: they were the largest single gain in the MoHex 2.0 paper.

## 6. Proof of concept: learning move ratings from MoHex

The idea is to have MoHex play itself, note which kinds of moves it chooses, and use that to rate moves in our search, in place of our hand-set rules. The method comes from chess ratings:
- Each move is described by its local pattern: the 12 cells round it, where the opponent last played, and how far it is from the edges.
- Each pattern gets an Elo-style weight, fitted so that MoHex's actual choices come out as likely as possible.
- This is Coulom's method (2007), and MoHex 2.0 uses it too.

It needs no network and no generations. The result is a table of about 6,000 numbers, and fitting it takes seconds.

We planned 4,000 games but stopped after 195, because generating them kept the laptop busy for hours. Even so:
- **Predicting MoHex:** the learned ratings picked MoHex's move as their top choice 41% of the time, on games held back from training. The hand-set ratings managed 8%.
- **Against MoHex:** **8 / 20**, against 3 / 20 before, with the same setup as every earlier test. That is our best result by far. We won with both colours in two openings (a4 and a8), which no earlier version managed.
- **Without any prior:** the same bot, with every move given the same prior, won **0 / 20**. So the prior matters a great deal. Our hand-set rules gave 3 / 20, and the learned weights 8 / 20.

## Where next

1. **More training games.** We could add a free corpus of about 350 strong human games, or generate more MoHex games overnight with fewer processes.
2. **Time management.** We use only 30–60 seconds of the 5 minutes per game.
3. **A proof-number solver** running alongside the search.
