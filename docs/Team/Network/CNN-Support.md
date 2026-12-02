# Convolutional networks (CNNs) in the bot

The bot can now run **convolutional networks with residual blocks**, as AlphaZero does, as well as the original fully connected ones. The network is trained in PyTorch and run by our own C++ code. We wrote and tuned that C++ code ourselves: it is about 11× faster than the first version, and faster than PyTorch for the network sizes we are likely to use.

The bot plays with a **CNN with a 5×5 first layer and 4 residual blocks of 32 channels**, described in [Architecture.md](Architecture.md). Its weights are random until training works (see [Self-Play-Training-Plan.md](../Training/Self-Play-Training-Plan.md)).

There is also a **second, optional evaluator** that runs the same network with PyTorch's AOTInductor (see [below](#second-evaluator-aotinductor-optional)). It is off by default, until we can compare the two on an x86 Linux machine.

## How to use it

Run these from `agents/Dev/EvalNetwork/training`:

```bash
# A random network of the bot's shape (HexConvNet() in model.py)
python3 export.py ../weights/best.bin --seed 0

# A random CNN of another size: 16 channels, 2 residual blocks (--stem-kernel 3 for a 3×3 first layer)
python3 export.py ../weights/best.bin --conv 16 2 --seed 0

# A random fully connected network
python3 export.py ../weights/best.bin --hidden 128 64 --seed 0

# A trained network: the checkpoint records which kind of network it is
python3 export.py ../weights/best.bin --checkpoint checkpoints/MODEL.pt
```

Then rebuild the bot from the repository root with `bash agents/Dev/build.sh`. The bot always plays with `agents/Dev/EvalNetwork/weights/best.bin`.

## The network

`HexConvNet(channels, blocks, stem_kernel=5)` in [model.py](../../../agents/Dev/EvalNetwork/training/model.py). [Architecture.md](Architecture.md) explains it with diagrams.

```
input: 3 planes of 11×11
  │
  ├─ 5×5 convolution (sees every bridge) → batch norm → ReLU
  ├─ residual blocks × `blocks`:  x + (conv → BN → ReLU → conv → BN), then ReLU
  │
  ├─> value head:   1×1 convolution → BN → ReLU → fully connected (121 → 64) → ReLU → 1 → tanh
  └─> policy head:  1×1 convolution → one logit per cell (121)
```

**The three input planes:**

| Plane | Contents |
| --- | --- |
| 0 | The stones of the side to move |
| 1 | The opponent's stones |
| 2 | **All 1s** |

Plane 2 exists because a convolution pads the board's edges with 0, and an empty cell is also 0. Without it, the network could not tell the edge of the board from an empty cell, and in Hex the edges are what you connect. KataGo uses the same trick. The board is still mirrored for Blue, so the network always plays top to bottom.

**Batch norm** is used in training but folded into the convolution before it when exporting, so the C++ never runs it.

## Weights file (version 2)

[export.py](../../../agents/Dev/EvalNetwork/training/export.py) writes it, and `Network::load` in [Network.cpp](../../../agents/Dev/TreeSearch/bot/src/evaluation/Network.cpp) reads it. The C++ needs no changes when the layers change. The supported layers are:

| Layer | Notes |
| --- | --- |
| `Linear` | Fully connected |
| `Conv2d` | Odd square kernel, stride 1, output stays 11×11 |
| `Residual` | output = input + body(input) |
| `ReLU`, `Tanh` | |
| `BatchNorm2d` | Only straight after a `Conv2d`; folded into it on export |
| `Flatten` | Not written: the C++ keeps all values in one flat list in PyTorch's order |

Version 1 files, from before the third input plane, are refused with a clear error.

## Design decisions

### 1. Our own C++ code by default, with LibTorch as an option

We could load the model in C++ with LibTorch instead. PyTorch is in the marking image, so this is allowed, and it is built as an option (see [below](#second-evaluator-aotinductor-optional)). It is not the default because:

- **Speed:** after tuning, our code is faster for small and medium networks (table below). LibTorch also takes about 10–15 µs for every call, even for a tiny network.
- **CPU use while paused:** LibTorch keeps its own pool of worker threads, which can carry on using the CPU after a call has finished. The marking checks for CPU use while our bot is paused, and that gets games reviewed by hand.
- **Build risk:** `build.sh` would have to link against the image's PyTorch install. The TorchScript method in most tutorials is deprecated, so we would need `torch.export` with AOTInductor instead.

**When to revisit:** if the x86 measurements show AOTInductor is clearly faster at the network size we train.

### 2. Each search thread runs the network itself (no batching)

With 8 threads, each thread was only about 10% slower than with 1, so the threads don't get in each other's way. Batching mainly spreads the fixed cost of each call across many positions, and our code has almost no fixed cost. Batching would also make threads wait for a batch to fill, and the search would run on older information. **It is only worth it if we switch to LibTorch.**

## How the C++ convolution was made fast

Measured on an Apple M5 Pro, 1 thread, random 32×4 network, in microseconds per position:

| Step | Time | Kept? |
| --- | --- | --- |
| Simple version: loop over output channel, input channel, kernel tap, then cell | 2,456 | — |
| Innermost loop over output channels, which sit next to each other in memory | 588 | ✅ |
| Output channels in blocks of 16, so the running totals stay in registers | 466 | ✅ |
| 4 neighbouring cells at once, relying on the compiler to vectorise | 1,557 | ❌ The compiler gave up vectorising |
| 4 cells at once, written with explicit 8-float vector types | **214** | ✅ |
| 6 cells at once | 257 | ❌ Slower on every network |
| Not skipping zero inputs | mixed | ❌ Faster for small networks, slower for large ones |

**The final version** ([Network.cpp](../../../agents/Dev/TreeSearch/bot/src/evaluation/Network.cpp), `sumBlock`):
- Copies the input into a buffer with a **border of zeros**, so there are no checks for the board's edge in the inner loop.
- Works out **4 neighbouring cells × 16 output channels** at a time, so each weight read from memory is used 4 times.
- Uses GCC/Clang **vector types** (8 floats). These become AVX2 with fused multiply-add on the marking machine (`-march=x86-64-v3` in `build.sh`) and NEON on ARM Macs.
- Stores the weights as `[kernel row][kernel column][in][out]`, converted from PyTorch's layout when the file is read.

### Results: microseconds per position, 1 thread

| Network | First version | Now | PyTorch, batch size 1 | PyTorch, batch size 16 |
| --- | --- | --- | --- | --- |
| Fully connected (128, 64) | 4.5 | **3.3** | 15.6 | 1.3 |
| CNN 16 channels × 2 blocks | 323 | **45** | 124 | 29 |
| CNN 32 × 4 | 2,456 | **214** | 310 | 143 |
| CNN 64 × 6 | 14,524 | 1,115 | **778** | 736 |

Using 8 threads gives about 7× these rates. With a random 32×4 CNN, every move in a full game reached the 10,000-simulation limit in under 1 second, compared with 2,911 simulations before this work.

## Testing

| Test | What it checks | How to run |
| --- | --- | --- |
| [test_agent.cpp](../../../agents/Dev/TreeSearch/tests/test_agent.cpp) | A hand-calculated convolution (direction, padding at the edges, residual block); refusal of bad shapes and damaged files; both colours treated the same | Command at the top of the file |
| [test_match.py](../../../agents/Dev/EvalNetwork/training/test_match.py) | The C++ and PyTorch outputs agree (largest difference about 1e-7) for 4 fully connected and 3 CNN shapes, with random batch-norm values so that folding is tested | `python3 test_match.py` |

`test_match.py` was confirmed to **fail** when batch-norm folding was deliberately broken. All tests also pass when built for x86-64 with AVX2 and run under Rosetta.

## Second evaluator: AOTInductor (optional)

This runs the network through **LibTorch, from the PyTorch installed in the marking image**. It is behind the same `Evaluator` interface, so the search doesn't change. The weights file `best.bin` stays the only copy of the network: `aoti_export.py` reads it back into PyTorch and compiles it.

```
best.bin ──export.py's load_network──> PyTorch model ──torch.export + AOTInductor──> best_aoti/ (a compiled .so)
                                                                                          │
cpp_agent (built with HEX_AOTI=1) ──AotiEvaluator──> LibTorch's AOTIModelPackageLoader ────┘
```

### How to use it

```bash
# Build with LibTorch, and compile best.bin into EvalNetwork/weights/best_aoti/
HEX_AOTI=1 bash agents/Dev/build.sh

# Then set EVALUATOR = "aoti" in agents/Dev/DevAgent.py
# For marked games, also set AOTI_DEFAULT=1 in build.sh: the markers run plain "bash build.sh"

# Check that both evaluators match PyTorch (takes about 30 s)
cd agents/Dev/EvalNetwork/training && python3 test_match.py --aoti
```

The bot picks the evaluator from its network path: a **folder** means AOTInductor, a **`.bin` file** means our own code. A default build given a folder exits with "built without AOTInductor (build with HEX_AOTI=1)".

### How it keeps to the rules

| Rule | How |
| --- | --- |
| Only libraries from the image | It links the image's own PyTorch install, and bundles no copies |
| Compiled parts are rebuilt by `build.sh` | `best_aoti/` contains a compiled `.so`, so `build.sh` regenerates it from `best.bin` |
| No files read outside our folder | The package is unpacked into `best_aoti/` at build time. A `.pt2` file would be unpacked into `/tmp` when the bot starts |
| No CPU use while paused | LibTorch is set to 1 thread (`at::set_num_threads(1)`). `DevAgent.py` also sets `OMP_NUM_THREADS=1` and `OMP_WAIT_POLICY=PASSIVE` |
| Works on the marking CPU | `aoti_export.py` sets `ATEN_CPU_CAPABILITY=avx2`, so Inductor doesn't use AVX-512 just because the build machine has it |

### Results on the Mac: microseconds per position

| Network | Own code, 1 thread | AOTInductor, 1 thread | Own code, 8 threads | AOTInductor, 8 threads |
| --- | --- | --- | --- | --- |
| Fully connected (128, 64) | **2.3** | 4.6 | **3.4** | 17.5 |
| CNN 16 × 2 | **40** | 52 | **50** | 112 |
| CNN 32 × 4 | **213** | 741 | **260** | 6,019 |
| CNN 64 × 6 | **1,121** | 1,169 | **1,472** | 8,687 |

On 8 threads, AOTInductor CNNs barely run faster than on 1. **This is a Mac-only problem.** PyTorch for Mac has no oneDNN (`USE_MKLDNN=OFF`), so its convolutions use NNPACK, whose single shared thread pool makes the threads queue for it. That showed up as more than 2 minutes of system CPU time in a 10-second test. The Linux PyTorch in the marking image uses oneDNN instead. **So these numbers don't say which evaluator wins on the marking machine.**

All games played through the harness with AOTInductor, with both the default network and a 32×4 CNN, and `test_match.py --aoti` passes for all 7 network shapes.

## Still to do

- [ ] **Build in the `hex-build` Docker image (GCC 13)** before the dry run on 14 Dec, both `bash build.sh` and `HEX_AOTI=1 bash build.sh`. So far both have only been built with Apple Clang.
- [ ] **Compare the two evaluators on a real x86 Linux machine,** such as a lab PC or a cloud VM (Docker on a Mac emulates x86, so its timings are meaningless). Time both at the network size we train, on 1 and 8 threads, then choose the default.
- [ ] If AOTInductor wins: run `check_submission.py` and check there are no `rule check` warnings (CPU use while paused), and that start-up stays well under 3 minutes. LibTorch takes a moment to load.
- [ ] Re-measure speed on x86. The marking machine is a 2 GHz Xeon, and Docker on a Mac emulates x86, so its timings aren't reliable.
- [ ] Choose the CNN size by playing strength against moves per second, once training works.
- [ ] Possibly add the benchmark program to the repository. It is currently a one-off script.
