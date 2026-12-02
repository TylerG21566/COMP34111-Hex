"""Trains the network on self-play games.

    python3 train.py data/gen0.bin --out checkpoints/gen1.pt --export ../weights/gen1.bin
    python3 train.py data/gen*.bin --init checkpoints/gen1.pt --window 20000 --out checkpoints/gen2.pt

loss = (result - value)^2 + cross-entropy(visit shares, policy). Some games are
held back to measure the loss, and the weights with the lowest held-back loss
are kept, so the network can't just memorise its training games.
"""

import argparse
import copy
import time
from pathlib import Path

import numpy as np
import torch

import games
from encode import CELLS, SIZE, encode, network_cell
from export import export_network
from model import HexConvNet, load_checkpoint, save_checkpoint

DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def load(paths, window):
    """Positions from the files, the last `window` games only, and each one's game number."""
    positions = np.concatenate([games.read_positions(p) for p in paths])
    starts = np.flatnonzero((positions["cells"] != 0).sum(1) == 0)  # every game starts empty
    if window and len(starts) > window:
        positions = positions[starts[-window]:]
    game = np.cumsum((positions["cells"] != 0).sum(1) == 0) - 1
    return positions, game


class Data:
    def __init__(self, positions):
        def tensor(field, dtype):
            return torch.from_numpy(positions[field].astype(dtype)).to(DEVICE)
        self.cells, self.to_move = tensor("cells", np.uint8), tensor("to_move", np.uint8)
        self.result, self.full = tensor("result", np.float32), tensor("full", np.float32)
        self.policy = tensor("policy", np.float32)

    def __len__(self):
        return len(self.result)

    def batch(self, index, rotate=None):
        """Inputs and targets as the network sees them: mirrored for Blue, like
        encode.py, and turned 180 degrees where `rotate` (the same position in Hex)."""
        cells, mover = self.cells[index], self.to_move[index, None]
        planes = [(cells == mover).float(), ((cells != 0) & (cells != mover)).float(),
                  self.policy[index]]
        transpose = lambda t: t.view(-1, SIZE, SIZE).transpose(1, 2).reshape(-1, CELLS)
        planes = [torch.where(mover == 2, transpose(t), t) for t in planes]
        if rotate is not None:
            planes = [torch.where(rotate[:, None], t.flip(1), t) for t in planes]
        mine, theirs, target = planes
        inputs = torch.cat([mine, theirs, torch.ones_like(mine)], 1)
        return inputs, self.result[index], target, self.full[index]


def check_encoding(data, count=32):
    """Stops if batch() disagrees with encode.py (which test_match.py checks against the C++)."""
    inputs, _, target, _ = data.batch(torch.arange(count, device=DEVICE))
    for i in range(count):
        cells = data.cells[i].tolist()
        board = ",".join("".join("0RB"[cells[x * SIZE + y]] for y in range(SIZE)) for x in range(SIZE))
        colour = "RB"[data.to_move[i].item() - 1]
        expected = np.zeros(CELLS, np.float32)
        expected[[network_cell(c, colour) for c in range(CELLS)]] = data.policy[i].cpu().numpy()
        assert np.array_equal(inputs[i].cpu().numpy(), encode(board)), f"inputs of position {i}"
        assert np.array_equal(target[i].cpu().numpy(), expected), f"policy target of position {i}"


def losses(model, data, index, rotate=None):
    inputs, result, target, full = data.batch(index, rotate)
    value, logits = model(inputs)
    policy = -(target * torch.log_softmax(logits, 1)).sum(1)
    return {"value": ((value - result) ** 2).mean(),
            "policy": (policy * full).sum() / full.sum().clamp(min=1),  # only full-size searches
            "top move": (logits.argmax(1) == target.argmax(1)).float().mean()}


@torch.no_grad()
def evaluate(model, data, size=4096):
    model.eval()
    totals = {}
    for i in range(0, len(data), size):
        index = torch.arange(i, min(i + size, len(data)), device=DEVICE)
        for k, v in losses(model, data, index).items():
            totals[k] = totals.get(k, 0) + v.item() * len(index)
    return {k: v / len(data) for k, v in totals.items()}


def show(scores):
    return " ".join(f"{k} {v:.3f}" for k, v in scores.items())


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("games", nargs="+", help="selfplay game files, oldest first")
    parser.add_argument("--out", required=True, help="checkpoint to write")
    parser.add_argument("--init", help="checkpoint to continue from (default: a new HexConvNet())")
    parser.add_argument("--export", help="also write a weights file for the bot")
    parser.add_argument("--window", type=int, help="use only the last WINDOW games")
    parser.add_argument("--epochs", type=float, default=2)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--validation", type=float, default=0.05, help="share of games held back")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    positions, game = load(args.games, args.window)
    games.check(positions)
    held = np.random.default_rng(args.seed).random(game[-1] + 1) < args.validation
    held[0] = True  # always at least one game
    train, test = Data(positions[~held[game]]), Data(positions[held[game]])
    check_encoding(train)
    print(f"{len(train)} training positions, {len(test)} held back, on {DEVICE}")

    model = (load_checkpoint(args.init) if args.init else HexConvNet()).to(DEVICE)
    optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps = int(args.epochs * len(train) / args.batch) + 1
    best = evaluate(model, test)
    best_step, best_weights = 0, copy.deepcopy(model.state_dict())
    print(f"start:  held back {show(best)}")

    start, totals = time.monotonic(), {}
    for step in range(1, steps + 1):
        model.train()
        index = torch.randint(len(train), (args.batch,), device=DEVICE)
        scores = losses(model, train, index, rotate=torch.rand(args.batch, device=DEVICE) < 0.5)
        optimiser.zero_grad()
        (scores["value"] + scores["policy"]).backward()
        optimiser.step()
        totals = {k: totals.get(k, 0) + v.item() for k, v in scores.items()}

        if step % max(1, steps // 10) == 0 or step == steps:
            held_back = evaluate(model, test)
            if held_back["value"] + held_back["policy"] < best["value"] + best["policy"]:
                best, best_step, best_weights = held_back, step, copy.deepcopy(model.state_dict())
            n = step % max(1, steps // 10) or max(1, steps // 10)
            print(f"step {step}/{steps}:  training {show({k: v / n for k, v in totals.items()})}"
                  f"  |  held back {show(held_back)}  [{time.monotonic() - start:.0f} s]")
            totals = {}

    model.load_state_dict(best_weights)
    model.to("cpu").eval()
    print(f"kept the weights from step {best_step}: held back {show(best)}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    save_checkpoint(model, args.out)
    if args.export:
        export_network(model, args.export)
    print(f"saved {args.out}" + (f" and {args.export}" if args.export else ""))


if __name__ == "__main__":
    main()
