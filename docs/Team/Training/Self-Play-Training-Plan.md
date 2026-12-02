# Training plan: self-play

**Goal:** train the bot's network by letting the bot play against itself. This is the AlphaZero method. The search code and the network already work, but the network's weights are still random.

## The loop

```mermaid
flowchart LR
    A["1. Self-play<br/>best network plays itself"] --> B["2. Record<br/>positions, search visits, result"]
    B --> C["3. Train<br/>a new network on recent games"]
    C --> D["4. Test<br/>new network vs best network"]
    D -->|"wins ≥ 55%"| E["New network becomes best"]
    D -->|"otherwise"| A
    E --> A
```

## The steps

**1. Self-play** (C++, new mode in `agents/Dev/TreeSearch/modes/SelfPlay/`)
- The bot plays full games against itself, using the current best network.
- **Search size:** start at about 200 simulations per move, and tune this by measuring how many games per hour we get.
- **Variety:** add random noise to the move ratings at the root of the search (AlphaZero's "Dirichlet noise", with α ≈ 0.08 and weight 0.25). For about the first 10 moves, choose moves at random in proportion to their visit counts, not always the most visited move. Without these, every game comes out the same.
- **Use all 8 CPUs** by running several games at once. A single game's search can use 1 thread.

**2. Record** (one file per batch of games)
- For each position: the board, the search's visit counts for each move (the **policy target**), and the side to move.
- When the game ends, give each position the **result**, from the point of view of the side to move: +1 for a win, −1 for a loss (the **value target**).
- **Free extra data:** Hex looks the same after turning the board 180°, so each position can be stored twice.

**3. Train** (Python, `agents/Dev/EvalNetwork/training/`)
- **Loss** = value error (result − value)² + policy error (cross-entropy against the visit counts) + a small penalty on large weights (weight decay).
- Train on a **sliding window** of the most recent games (e.g. the last 20,000), not all games ever played.
- Export the weights with `export.py`, and check the C++ and PyTorch outputs agree with `test_match.py`.

**4. Test**
- Play the new network against the current best, about 100 games, alternating colours.
- The new network replaces the best only if it wins **at least 55%** of games.
- Also play regularly against **fixed opponents**: the random agent, the Python MCTS bot, and earlier networks. These results are our evidence for the presentation.

## Stages

| Stage | Done when | Target date | Owner |
| --- | --- | --- | --- |
| A. Self-play mode writes game records | One batch of games recorded and read back in Python | Fri 4 Dec | |
| B. One full pass of the loop | A trained network is exported and loaded by the bot | Fri 4 Dec | |
| C. Loop runs on its own | Runs overnight without help, and keeps a log of every test result | Tue 8 Dec | |
| D. Varying the search size (from KataGo) | Compared with plain self-play on the same compute | Thu 10 Dec | |
| E. Freeze a candidate network | It beats the Python MCTS bot clearly, and the Docker build passes | Fri 11 Dec | |
| F. Dry run | Submitted with the best network | **Mon 14 Dec** | |
| G. Final | Only safe changes, such as better weights or tuned settings | **Fri 18 Dec** | |

## Risks and fallbacks

- **The first games are nearly random,** so early learning is slow. Fallback: start training on games played by the **Python MCTS bot** (it uses real rollouts) to give the network a head start.
- **Not enough compute:** if the trained network is still weak by 11 Dec, mix the network's value with a quick rollout (AlphaGo used a 50/50 mix), or submit the version without a network plus the win-in-one check.
- **Swap move:** self-play can ignore swap at first. The marked games use it, so the bot's choice to swap must be handled separately before the dry run.
- **Time limit:** each bot gets 5 minutes in total per game. Settings that are fine in self-play must still fit within that.

## Related

- [KataAI-Learnings.md](KataAI-Learnings.md): ways to make training cheaper.
- [Self-Play.md](Self-Play.md): how to use the self-play program and what it does. Full details, including the data format and first results, are in [Self-Play-Details.md](Self-Play-Details.md).
