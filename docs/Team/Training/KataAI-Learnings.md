# KataGo: what we can learn for training

KataGo is the strongest Go bot available today, and it is open source. It uses the same method as our bot: MCTS with the PUCT rule, one network with a policy head and a value head, and training only on games against itself. Its paper reports reaching the strength of a strong AlphaZero-style Go bot with **about 50× less compute**. Our main limit is compute, so these methods are the most relevant to us.

**Paper:** D. J. Wu (2019), *Accelerating Self-Play Learning in Go*, arXiv:1902.10565.

## The key idea

The two heads need different training data:

- The **policy head** needs **good searches**, so that its targets (the search's visit counts) are accurate.
- The **value head** needs **many games**, because each game gives only one result (who won).

AlphaZero gave every move a full search. That makes good policy data, but games are slow to produce, so the value head is short of games to learn from. KataGo's methods mostly fix this.

## Methods and whether they apply to us

| Method | What it does | Use for Hex | Priority |
| --- | --- | --- | --- |
| **Varying the search size** | About 1 in 4 self-play moves gets a full search (e.g. 600 simulations), and only those are used to train the policy. The rest get a quick search (e.g. 100) to make games faster to produce. Every game still trains the value head | Works as is. **Added**: see [Self-Play.md](Self-Play.md) | **High** |
| **Forced exploration plus target cleanup** | During self-play, moves the network rates highly get a guaranteed minimum number of visits at the root (about √(2 × prior × total visits)). Those forced visits are removed before the counts become the policy target | Works as is. **Added** (self-play only): see [Self-Play.md](Self-Play.md) | **Medium** |
| **Extra training targets** | The network also predicts other things, such as who owns each point at the end of the game and the opponent's next move. More targets per game means more learning per game | Adapt it: predict **which cells end up in the winning chain**, and the opponent's next move. Needs an extra head | **Medium** |
| **Global pooling layers** | Some layers average over the whole board, so every point can see the whole board | Could help with long connections across the board. Only useful once we use convolutional layers | Low |
| **Hand-made input features** | Adds Go-specific inputs, such as liberties and ladders | Adapt it: add inputs for **bridges** and for groups connected to our own edges | Low |
| **Many board sizes and rule sets** | One network plays on board sizes from 9×9 to 19×19 under several rule sets | Does not apply: we only play 11×11 | None |

## Recommendation

1. Build the basic self-play loop first (see [Self-Play-Training-Plan.md](Self-Play-Training-Plan.md)).
2. Add **varying the search size** next. It costs little and directly fixes our expected bottleneck: producing games.
3. Add forced exploration and the extra targets only if there is time. For each method, compare networks trained with and without it, and keep the results for the presentation.
