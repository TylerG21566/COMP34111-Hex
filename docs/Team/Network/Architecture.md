# The network's architecture

The planned network for the bot is a **residual CNN** with two heads, as in AlphaZero, but much smaller:

- **Trunk:** a 5×5 first layer, then **4 residual blocks of 32 channels**.
- **Value head:** says who is winning.
- **Policy head:** says which moves look good.

> **Status:** this is **the bot's network**: `HexConvNet()` in [model.py](../../../agents/Dev/EvalNetwork/training/model.py), written to `EvalNetwork/weights/best.bin`. Its weights are **random** until training works (see [Self-Play-Training-Plan.md](../Training/Self-Play-Training-Plan.md)). To recreate the random network: `python3 export.py ../weights/best.bin --seed 0` in `agents/Dev/EvalNetwork/training`.

## The whole network

```mermaid
flowchart TB
    IN["<b>Input</b><br/>3 planes × 11×11"]
    STEM["<b>First layer</b><br/>5×5 conv → batch norm → ReLU<br/>32 × 11×11"]
    B1["Residual block 1"]
    B2["Residual block 2"]
    B3["Residual block 3"]
    B4["Residual block 4"]
    IN --> STEM --> B1 --> B2 --> B3 --> B4
    B4 --> V1["1×1 conv → BN → ReLU<br/>1 × 11×11"]
    B4 --> P1["1×1 conv<br/>1 × 11×11"]
    subgraph VALUE ["Value head: who is winning?"]
        V1 --> V2["flatten: 121"] --> V3["fully connected 121 → 64, ReLU"] --> V4["fully connected 64 → 1, tanh"]
    end
    subgraph POLICY ["Policy head: which moves look good?"]
        P1 --> P2["flatten: 121 scores"] --> P3["softmax (in the C++)"]
    end
    V4 --> VOUT["<b>value</b><br/>one number from −1 (losing) to +1 (winning)"]
    P3 --> POUT["<b>policy</b><br/>121 probabilities, one per cell"]
```

The board stays **11×11 the whole way through**. Only the number of channels (layers of numbers stacked on each cell) changes:

```
              channels   board
input             3      11×11    ▢▢▢
first layer      32      11×11    ▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢
block 1          32      11×11    ▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢
block 2          32      11×11    ▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢
block 3          32      11×11    ▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢
block 4          32      11×11    ▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢
                           ├──> value head  → 1 number
                           └──> policy head → 121 numbers
```

Each channel is a **map of one feature** over the board. For example, one might come to mean "a bridge of mine is under attack here", once the network is trained. Nobody chooses the features: training finds them.

## The input: 3 planes

The board is always shown **from the side to move**. For Blue it is mirrored (rows and columns swapped), so the network always plays **top to bottom**.

An example on a 5×5 section of the board (X = mine, O = theirs):

```
board          plane 0 (mine)   plane 1 (theirs)   plane 2
. . . . .      0 0 0 0 0        0 0 0 0 0          1 1 1 1 1
. X . O .      0 1 0 0 0        0 0 0 1 0          1 1 1 1 1
. . X . .      0 0 1 0 0        0 0 0 0 0          1 1 1 1 1
. O . . .      0 0 0 0 0        0 1 0 0 0          1 1 1 1 1
. . . . .      0 0 0 0 0        0 0 0 0 0          1 1 1 1 1
```

**Why plane 2:** a convolution treats everything off the board as 0. Without a plane of 1s, an empty cell (0, 0) would look exactly like off the board, and the network couldn't find the edges it has to connect.

## 1. The first layer (5×5)

The board is stored as a square grid. Each row is shifted half a cell on screen, which gives the hexagon look. A 5×5 filter around cell `C` sees:

```
.  .  .  B  .        n = C's 6 neighbours
.  B  n  n  B        B = C's 6 bridge partners
.  n  C  n  .        (two stones that share two empty neighbours)
B  n  n  B  .
.  B  .  .  .
```

A 3×3 filter (the middle square) would see all 6 neighbours but only 2 of the 6 bridge partners. 5×5 sees **every bridge from the first layer**. It costs little, because this layer reads only 3 planes: it adds about 2% to the network's total work.

## 2. A residual block (× 4)

```mermaid
flowchart TB
    X["input: 32 × 11×11"] --> C1["3×3 conv, 32 → 32"] --> BN1["batch norm"] --> R1["ReLU"]
    R1 --> C2["3×3 conv, 32 → 32"] --> BN2["batch norm"]
    BN2 --> ADD(("+"))
    X -- "skip: copied unchanged" --> ADD
    ADD --> R2["ReLU"] --> OUT["output: 32 × 11×11"]
```

- The block computes **output = input + change**, so it only has to learn a correction.
- The **skip path** lets training reach the early layers, and keeps what earlier blocks found.
- **Batch norm** helps training. When exporting, it is folded into the convolution before it, so the C++ never runs it.

## 3. How far each cell can see

Each 3×3 layer lets every cell take in its neighbours' results, so its view grows by 1 cell in each direction. The 5×5 first layer grows it by 2.

| After | Layers so far | Each cell sees |
| --- | --- | --- |
| First layer | 1 | 5×5 |
| Block 1 | 3 | 9×9 |
| Block 2 | 5 | 13×13: the whole board, but only from the centre cell |
| Block 3 | 7 | 17×17 |
| Block 4 | 9 | 21×21: **the whole board from every cell**, even a corner |

```
first layer     block 1           block 4
                                  ┌───────────────────┐
                ┌─────────┐       │                   │
  ┌─────┐       │         │       │  the whole 11×11  │
  │  C  │       │    C    │       │  board, from any  │
  └─────┘       │         │       │  cell C           │
                └─────────┘       └───────────────────┘
```

A cell in a corner is 10 rows and 10 columns from the opposite corner, so it needs a 21×21 view to see it. That's why 4 blocks is about the smallest network where every cell can see the whole board. Seeing is only the start: the layers also combine what they see into whole chains of stones and bridges, and whether those reach the edges.

## 4. The two heads

| | Value head | Policy head |
| --- | --- | --- |
| Question | Who is winning? | Which moves look good? |
| Path | 1×1 conv to 1 channel → fully connected 121 → 64 → 1 → tanh | 1×1 conv to 1 channel → one score per cell |
| Output | One number from −1 to +1 | 121 probabilities (softmax) |
| Used by the search for | **Scoring a new position**, in place of a random rollout | **Choosing which moves to explore** (the prior in the PUCT formula) |
| Trained against | The game's result (+1 win, −1 loss) | The search's visit counts |

The value head ends in a **fully connected** layer because "who is winning" depends on the whole board at once. The policy head stays **convolutional**: a move's score depends on what is around that cell.

## Size and cost

| Part | Parameters |
| --- | --- |
| First layer (5×5, 3 → 32) | 2,464 |
| 4 residual blocks (8 convolutions, 32 → 32) | 74,240 |
| Value head | 7,907 |
| Policy head | 33 |
| **Total** | **84,644** |

Batch-norm parameters are counted here. After folding they become one bias per channel.

- **Work per position:** about 9 million multiply-adds, almost all in the residual blocks.
- **Speed:** about 210–330 µs per position on 1 thread with our C++ on the Mac, depending on the build. The 5×5 first layer measured only about 1.5% slower than 3×3. 8 threads give about 7× the rate. A full game against a simple agent used about 20 s of the 5-minute budget.

Bigger networks are possible later (see [CNN-Support.md](CNN-Support.md) for speeds), but a small network learns faster with the compute we have.

## How it compares

| | Our network | AlphaZero (Go) | KataHex (Hex, 2024) |
| --- | --- | --- | --- |
| Blocks × channels | 4 × 32 | 20 or 40 × 256 | 18 × 384 |
| Parameters | ~85 thousand | ~23–46 million | tens of millions |
| Training | About a week, on CPUs | Thousands of TPUs | Months, on 2 GPUs |

## Where it is in the code

| What | File |
| --- | --- |
| The network (PyTorch) | [model.py](../../../agents/Dev/EvalNetwork/training/model.py): `HexConvNet`, `ResidualBlock` |
| The input planes | [encode.py](../../../agents/Dev/EvalNetwork/training/encode.py) (Python), [Encoding.cpp](../../../agents/Dev/TreeSearch/bot/src/evaluation/Encoding.cpp) (C++) |
| Writing the weights file | [export.py](../../../agents/Dev/EvalNetwork/training/export.py) |
| Running it in the bot | [Network.cpp](../../../agents/Dev/TreeSearch/bot/src/evaluation/Network.cpp) |
| How the C++ was made fast | [CNN-Support.md](CNN-Support.md) |
