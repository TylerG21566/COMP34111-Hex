# Self-play: what it does and how to use it

## What it does

The `selfplay` program makes the bot **play games of Hex against itself** and records every position as **training data** for the network.

For each game:

1. Start from an empty board, Red to move. There is no swap.
2. For each move, run the bot's normal search. One move in 4 gets a **full search** (400 simulations), with a little random noise added to the move ratings at the root, so that games differ. The rest get a **fast search** (80 simulations, no noise), which makes games quicker (see "Varying the search size" below).
3. Record the position: the board, the side to move, whether the search was full, and the **policy target** (the share of the search's visits that went to each move, with forced visits taken out: see below).
4. Choose the move. The first move is any cell, chosen at random, so that the network learns how good every opening is: the swap decision and Red's choice of opening both depend on it. For the next 11 moves, choose at random in proportion to the visits (without forced visits), for varied games. After that, play the best move.
5. When someone connects, give every recorded position its **result**: +1 if the side to move in that position won the game, −1 if it lost.

Up to 8 games run at once, one thread each. The network then learns to predict the result (value head, from every position) and the search's visits (policy head, from full searches only).

With `uniform` in place of a network, every position gets the value 0 and every move the same rating, so the search relies only on the wins and losses it can prove. Use this for the first batch of training data (generation 0): the current network has random weights and would only add noise.

These changes do not affect the bot in marked games.

## Setup

Everything runs inside the course's Docker container.

1. Install **Docker Desktop**, start it, and leave it running.
2. In PowerShell, at the repository root:

   ```powershell
   docker build -t hex .
   docker run -it --cpuset-cpus=0-7 --memory=16g --name hex -v "${PWD}:/home/hex" hex bash
   ```

3. Next time, start the same container with `docker start -i hex`. Leave it by typing `exit`.

Edit files on Windows as usual: the container sees the same folder. Compile and run only inside the container.

> If a `.sh` script fails with `$'\r': command not found`, run this once: `sed -i 's/\r$//' agents/Dev/build_selfplay.sh`

## Build

From the repository root, inside the container:

```bash
bash agents/Dev/build_selfplay.sh
```

This writes the program `agents/Dev/selfplay`. Build again after every C++ change.

## Play games

```
agents/Dev/selfplay <network> <output file> [games] [simulations] [parallel] [seed] [full fraction] [fast simulations]
```

| Argument | Default | Meaning |
| --- | --- | --- |
| `network` | (required) | A weights file, such as `agents/Dev/EvalNetwork/weights/best.bin`, or the word `uniform` for no network |
| `output file` | (required) | Where the games are written. **New games are added to the end**: delete the file first for a fresh one |
| `games` | 100 | How many games to play |
| `simulations` | 400 | Simulations per move in a full search |
| `parallel` | 8 | How many games run at once |
| `seed` | 1 | The same seed gives the same games (only with `parallel` 1) |
| `full fraction` | 0.25 | The share of moves that get a full search (see below). 1 gives every move a full search, as before |
| `fast simulations` | 80 | Simulations per move in a fast search |

Two methods from KataGo ([KataAI-Learnings.md](KataAI-Learnings.md)) make the games quicker and the policy targets cleaner:

- **Varying the search size.** Each move gets a full search (`simulations`) with probability `full fraction`, and a fast search (`fast simulations`) otherwise. Fast searches have no noise. Only full searches train the policy: their records have `full` set, and `train.py` skips the policy of the others. Every move still trains the value. The defaults are 400 and 80: on average 160 simulations a move, less than the old 200 on every move. KataGo used 600 and 100, but on Go's 19×19 board, which has about 3 times as many moves as 11×11 Hex.
- **Forced visits and target pruning.** In full searches, each root move with prior P gets at least √(2 × P × root visits) visits, so moves the noise favours are really tried. Before the visits become the policy target, those forced visits are taken back out, as far as the PUCT rule would not have chosen the move anyway, and moves left with 1 visit or none are dropped. Moves in the first 12 are also sampled from these pruned visits.

Examples:

```bash
# A quick test: 16 games, no network, every move a 50-simulation search
agents/Dev/selfplay uniform /tmp/g0.bin 16 50 8 1 1

# With the bot's network, on the defaults (400 / 80 simulations, 1 move in 4 full)
agents/Dev/selfplay agents/Dev/EvalNetwork/weights/best.bin /tmp/net.bin 32

# Generation 0 training data: 5,000 games, every move a full 1,000-simulation search, about 6 minutes
agents/Dev/selfplay uniform agents/Dev/EvalNetwork/training/data/gen0.bin 5000 1000 8 1 1
```

It prints each game's length, then the totals, how many games Red won, and the speed in games per hour.

Keep real training data in `agents/Dev/EvalNetwork/training/data/`: Git ignores that folder, and `/tmp` is cleared when the container is removed.

Speed measured on one laptop: about **11,500 games/hour** with the network on the defaults (about 8,750 with the old 200 simulations on every move, so about 30% faster, with policy searches twice as big), and about **50,000 games/hour** with `uniform` at 1,000 simulations.

## Check the games

From `agents/Dev/EvalNetwork/training`:

```bash
python3 -c "import games; games.check(games.read_positions('/tmp/g0.bin'))"
```

It prints something like `16 games, 1486 positions: ok`, or stops at the first problem. It checks that:

- each policy target adds up to 1;
- every result is +1 or −1;
- within a game, the results alternate (each move switches sides);
- each game's last position is a win for its side to move;
- no policy target puts anything on an occupied cell.

To use the games in your own Python code:

```python
import games
positions = games.read_positions("path/to/file.bin")
positions["cells"]     # the boards: 0 empty, 1 Red, 2 Blue; cell (x, y) is x * 11 + y
positions["to_move"]   # 1 Red, 2 Blue
positions["result"]    # +1 / -1 for the side to move
positions["full"]      # 1 if a full search: only these policy targets are trained on
positions["policy"]    # the policy targets, 121 per position, by board cell
```

Boards are stored as they are on the board. They are not mirrored for Blue the way the network sees them: `encode.py` does that when training.
