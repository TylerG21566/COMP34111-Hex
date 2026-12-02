"""Checks that the C++ and PyTorch networks give the same outputs.

    python3 test_match.py           the bot's own network code (NetworkEvaluator)
    python3 test_match.py --aoti    also the AOTInductor evaluator (AotiEvaluator),
                                    with each network compiled by aoti_export.py

Compiles TreeSearch/tests/print_evaluation.cpp and compares its answers with
PyTorch, for networks of several shapes (fully connected and convolutional)
and random positions of both colours.
"""

import argparse
import os

import random
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from encode import CELLS, SIZE, encode, network_cell, side_to_move
from export import export_network
from torch import nn

from model import HexConvNet, HexNet, load_checkpoint, save_checkpoint

TREE_SEARCH = Path(__file__).resolve().parents[2] / "TreeSearch"
SHAPES = [
    lambda: HexNet((64,)),
    lambda: HexNet((128, 64)),
    lambda: HexNet((32, 32, 32)),
    lambda: HexNet(()),
    lambda: HexConvNet(channels=8, blocks=1, value_hidden=16, stem_kernel=3),
    lambda: HexConvNet(channels=24, blocks=2, value_hidden=16),  # SIMD blocks of 16 plus the rest
    lambda: HexConvNet(),  # the bot's network
]
TOLERANCE = 1e-5


def build(program: Path, aoti: bool) -> None:
    """Compiles print_evaluation, with LibTorch for the AOTInductor evaluator as
    build.sh does with HEX_AOTI=1."""
    sources = sorted((TREE_SEARCH / "bot" / "src").rglob("*.cpp"))
    flags, libraries = [], []
    if aoti:
        torch_dir = Path(os.path.dirname(torch.__file__))
        flags = ["-DHEX_WITH_AOTI",
                 f"-D_GLIBCXX_USE_CXX11_ABI={int(torch.compiled_with_cxx11_abi())}",
                 "-isystem", torch_dir / "include",
                 "-isystem", torch_dir / "include" / "torch" / "csrc" / "api" / "include"]
        if sys.platform.startswith("linux"):
            libraries.append("-Wl,--no-as-needed")
        libraries += ["-L", torch_dir / "lib", f"-Wl,-rpath,{torch_dir / 'lib'}",
                      "-ltorch", "-ltorch_cpu", "-lc10"]
    subprocess.run(
        ["g++", "-std=c++20", "-O2", *flags, "-I", TREE_SEARCH / "bot" / "include", "-o", program,
         TREE_SEARCH / "tests" / "print_evaluation.cpp", *sources, *libraries],
        check=True,
    )


def random_board(rng: random.Random) -> str:
    stones = rng.randrange(0, CELLS // 2)
    cells = ["0"] * CELLS
    for i, cell in enumerate(rng.sample(range(CELLS), stones)):
        cells[cell] = "RB"[i % 2]  # Red first, so both colours get to move
    return ",".join("".join(cells[x * SIZE:(x + 1) * SIZE]) for x in range(SIZE))


def randomise_batch_norm(model: nn.Module) -> None:
    """A new network's batch norms do nothing; these make export.py's folding count."""
    for layer in model.modules():
        if isinstance(layer, nn.BatchNorm2d):
            with torch.no_grad():
                layer.running_mean.uniform_(-0.5, 0.5)
                layer.running_var.uniform_(0.5, 2.0)
                layer.weight.uniform_(0.5, 1.5)
                layer.bias.uniform_(-0.5, 0.5)


def python_outputs(model: HexNet, board: str) -> np.ndarray:
    with torch.no_grad():
        value, logits = model(torch.from_numpy(encode(board)).unsqueeze(0))
    policy = torch.softmax(logits[0], dim=0).numpy()
    colour = side_to_move(board)
    cells = [policy[network_cell(cell, colour)] for cell in range(CELLS)]
    return np.array([value.item(), *cells])


def compare(program: Path, network: Path, model, boards: list[str]) -> float:
    """The largest difference between the C++ outputs for `network` and PyTorch's."""
    result = subprocess.run([program, network], input="\n".join(boards) + "\n",
                            capture_output=True, text=True, check=True,
                            env={**os.environ, "OMP_NUM_THREADS": "1"})
    cpp = np.array([line.split() for line in result.stdout.splitlines()], dtype=float)
    python = np.array([python_outputs(model, board) for board in boards])
    return np.abs(cpp - python).max() if cpp.shape == python.shape else np.inf


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--aoti", action="store_true",
                        help="also check the AOTInductor evaluator (needs a C++ compiler for "
                             "PyTorch, and takes a few seconds per network)")
    args = parser.parse_args()

    rng = random.Random(1)
    boards = [random_board(rng) for _ in range(200)]
    colours = [side_to_move(board) for board in boards]
    print(f"{colours.count('R')} positions with Red to move, {colours.count('B')} with Blue")

    failed = False
    with tempfile.TemporaryDirectory() as folder:
        program = Path(folder) / "print_evaluation"
        build(program, args.aoti)
        for seed, make in enumerate(SHAPES):
            torch.manual_seed(seed)
            new = make()
            randomise_batch_norm(new)
            # through a checkpoint as well, as in training
            save_checkpoint(new, Path(folder) / "model.pt")
            model = load_checkpoint(Path(folder) / "model.pt")
            weights = Path(folder) / "weights.bin"
            export_network(model, weights)

            checks = [("own code", weights)]
            if args.aoti:
                compiled = Path(folder) / "aoti"
                subprocess.run([sys.executable, Path(__file__).with_name("aoti_export.py"),
                                weights, compiled], check=True, capture_output=True)
                checks.append(("AOTInductor", compiled))
            for name, network in checks:
                difference = compare(program, network, model, boards)
                ok = difference < TOLERANCE
                failed |= not ok
                print(f"{'ok  ' if ok else 'FAIL'}  {name:11s} {model.config()}: "
                      f"largest difference {difference:.1e}")
    print("FAILED" if failed else "all match")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
