"""Writes a network to a weights file for the C++ bot.

    python3 export.py OUT.bin --checkpoint MODEL.pt          a trained network
    python3 export.py OUT.bin --seed 0                       an untrained network of the bot's
                                                             shape: HexConvNet() in model.py
    python3 export.py OUT.bin --conv 32 4 --seed 0           an untrained convolutional network
                                                             (32 channels, 4 residual blocks;
                                                             --stem-kernel sets the first layer's
                                                             kernel, 5 by default)
    python3 export.py OUT.bin --hidden 64 --seed 0           an untrained fully connected network

The file describes the network's layers, so the C++ needs no change when they
change. All numbers are little-endian:

    "HEXN", version (2)
    trunk, value head, policy head, each as: number of layers, then the layers

    Linear:   1, inputs, outputs, weights [outputs][inputs], bias [outputs]
    ReLU:     2
    Tanh:     3
    Conv2d:   4, in channels, out channels, kernel, weights [out][in][kernel][kernel], bias [out]
    Residual: 5, then its body as: number of layers, then the layers

Batch norm is folded into the convolution before it, and Flatten is not
written: the C++ keeps values as one flat list in PyTorch's order anyway.

Integers are unsigned 32-bit and weights are 32-bit floats. The readers are
Network::load in TreeSearch/bot/src/evaluation/Network.cpp, and load_network
below (used by aoti_export.py).
"""

import argparse
import os
import struct

import numpy as np
import torch
from torch import nn

from encode import SIZE
from model import HexConvNet, HexNet, ResidualBlock, load_checkpoint

MAGIC = b"HEXN"
VERSION = 2
LINEAR, RELU, TANH, CONV2D, RESIDUAL = 1, 2, 3, 4, 5


def _floats(tensor: torch.Tensor) -> bytes:
    values = tensor.detach().cpu().numpy().astype("<f4")
    if not np.isfinite(values).all():
        raise ValueError("the network has weights that are not numbers (did training diverge?)")
    return values.tobytes()


def _check_conv(conv: nn.Conv2d) -> int:
    """Returns the kernel size, or raises if the C++ cannot run this convolution."""
    kernel = conv.kernel_size[0]
    supported = (conv.kernel_size == (kernel, kernel) and kernel % 2 == 1
                 and conv.stride == (1, 1) and conv.padding == (kernel // 2, kernel // 2)
                 and conv.dilation == (1, 1) and conv.groups == 1
                 and conv.padding_mode == "zeros")
    if not supported:
        raise ValueError("Conv2d layers must have an odd square kernel, stride 1, "
                         "padding kernel // 2 with zeros, no dilation and no groups")
    return kernel


def _fold(conv: nn.Conv2d, norm: nn.BatchNorm2d | None) -> tuple[torch.Tensor, torch.Tensor]:
    """The weights and bias of one convolution that does what conv then norm do
    in evaluation mode (with the running averages)."""
    weight = conv.weight.detach()
    bias = conv.bias.detach() if conv.bias is not None else torch.zeros(conv.out_channels)
    if norm is None:
        return weight, bias
    if norm.running_mean is None or norm.running_var is None:
        raise ValueError("BatchNorm2d layers must keep running averages")
    scale = 1.0 / torch.sqrt(norm.running_var + norm.eps)
    shift = -norm.running_mean
    if norm.affine:
        scale = scale * norm.weight.detach()
    weight = weight * scale.view(-1, 1, 1, 1)
    bias = (bias + shift) * scale
    if norm.affine:
        bias = bias + norm.bias.detach()
    return weight, bias


def _layers(layers: nn.Sequential) -> bytes:
    """The number of layers written, then the layers."""
    modules = list(layers)
    written, data, i = 0, b"", 0
    while i < len(modules):
        layer = modules[i]
        if type(layer) is nn.Linear:
            if layer.bias is None:
                raise ValueError("Linear layers must have a bias")
            data += struct.pack("<III", LINEAR, layer.in_features, layer.out_features)
            data += _floats(layer.weight) + _floats(layer.bias)
        elif type(layer) is nn.Conv2d:
            kernel = _check_conv(layer)
            norm = None
            if i + 1 < len(modules) and type(modules[i + 1]) is nn.BatchNorm2d:
                norm = modules[i + 1]
                i += 1
            weight, bias = _fold(layer, norm)
            data += struct.pack("<IIII", CONV2D, layer.in_channels, layer.out_channels, kernel)
            data += _floats(weight) + _floats(bias)
        elif type(layer) is ResidualBlock:
            data += struct.pack("<I", RESIDUAL) + _layers(layer.body)
        elif type(layer) is nn.ReLU:
            data += struct.pack("<I", RELU)
        elif type(layer) is nn.Tanh:
            data += struct.pack("<I", TANH)
        elif type(layer) is nn.Flatten:
            i += 1
            continue  # nothing to do: the C++ values are always flat
        elif type(layer) is nn.BatchNorm2d:
            raise ValueError("BatchNorm2d is only supported straight after a Conv2d")
        else:
            raise TypeError(f"{type(layer).__name__} layers are not supported")
        written += 1
        i += 1
    return struct.pack("<I", written) + data


def export_network(model: nn.Module, path) -> None:
    data = MAGIC + struct.pack("<I", VERSION)
    for part in (model.trunk, model.value_head, model.policy_head):
        data += _layers(part)
    # written to another file first, so that a bot never reads half a network
    temporary = f"{path}.tmp"
    with open(temporary, "wb") as f:
        f.write(data)
    os.replace(temporary, path)


class _FlatConv(nn.Module):
    """A convolution on values kept flat, as the C++ keeps them: [channel][cell]."""

    def __init__(self, conv: nn.Conv2d):
        super().__init__()
        self.conv = conv

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x.view(x.shape[0], -1, SIZE, SIZE)).flatten(1)


class _FlatResidual(nn.Module):
    def __init__(self, body: nn.Sequential):
        super().__init__()
        self.body = body

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.body(x)


class LoadedNetwork(nn.Module):
    """A network read back from a weights file. It gives the same outputs as the
    network that was exported, and as the C++ bot."""

    def __init__(self, trunk: nn.Sequential, value_head: nn.Sequential,
                 policy_head: nn.Sequential):
        super().__init__()
        self.trunk, self.value_head, self.policy_head = trunk, value_head, policy_head

    def forward(self, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns the values (batch) and the policy logits (batch, CELLS)."""
        features = self.trunk(inputs)
        return self.value_head(features).squeeze(-1), self.policy_head(features)


class _Reader:
    def __init__(self, data: bytes):
        self.data, self.position = data, 0

    def ints(self, count: int) -> tuple[int, ...]:
        values = struct.unpack_from(f"<{count}I", self.data, self.position)
        self.position += 4 * count
        return values

    def floats(self, *shape: int) -> torch.Tensor:
        count = int(np.prod(shape))
        values = np.frombuffer(self.data, dtype="<f4", count=count, offset=self.position)
        self.position += 4 * count
        return torch.from_numpy(values.astype(np.float32)).reshape(shape)

    def layers(self) -> nn.Sequential:
        layers = []
        for _ in range(self.ints(1)[0]):
            kind = self.ints(1)[0]
            if kind == LINEAR:
                inputs, outputs = self.ints(2)
                layer = nn.Linear(inputs, outputs)
                layer.weight.data = self.floats(outputs, inputs)
                layer.bias.data = self.floats(outputs)
            elif kind == CONV2D:
                inputs, outputs, kernel = self.ints(3)
                conv = nn.Conv2d(inputs, outputs, kernel, padding=kernel // 2)
                conv.weight.data = self.floats(outputs, inputs, kernel, kernel)
                conv.bias.data = self.floats(outputs)
                layer = _FlatConv(conv)
            elif kind == RELU:
                layer = nn.ReLU()
            elif kind == TANH:
                layer = nn.Tanh()
            elif kind == RESIDUAL:
                layer = _FlatResidual(self.layers())
            else:
                raise ValueError(f"unknown kind of layer {kind}")
            layers.append(layer)
        return nn.Sequential(*layers)


def load_network(path) -> LoadedNetwork:
    """Reads a weights file written by export_network."""
    with open(path, "rb") as f:
        reader = _Reader(f.read())
    if reader.data[:4] != MAGIC:
        raise ValueError(f"{path} was not written by export.py")
    reader.position = 4
    if reader.ints(1)[0] != VERSION:
        raise ValueError(f"{path} has a different format version")
    network = LoadedNetwork(reader.layers(), reader.layers(), reader.layers())
    if reader.position != len(reader.data):
        raise ValueError(f"{path} has extra data at the end")
    return network.eval()


def main():
    parser = argparse.ArgumentParser(description="Write a network for the C++ bot.")
    parser.add_argument("out", help="the weights file to write")
    shape = parser.add_mutually_exclusive_group()
    shape.add_argument("--checkpoint", help="a checkpoint from training")
    shape.add_argument("--hidden", type=int, nargs="+",
                       help="an untrained fully connected network with these hidden layer sizes")
    shape.add_argument("--conv", type=int, nargs=2, metavar=("CHANNELS", "BLOCKS"),
                       help="an untrained convolutional network")
    parser.add_argument("--stem-kernel", type=int, default=5,
                        help="kernel size of a --conv network's first layer (default: 5)")
    parser.add_argument("--seed", type=int, default=0,
                        help="random seed of an untrained network (default: 0)")
    args = parser.parse_args()

    if args.checkpoint:
        model = load_checkpoint(args.checkpoint)
    else:
        torch.manual_seed(args.seed)
        if args.hidden:
            model = HexNet(tuple(args.hidden))
        elif args.conv:
            model = HexConvNet(*args.conv, stem_kernel=args.stem_kernel)
        else:
            model = HexConvNet()  # the bot's network
    model.eval()
    export_network(model, args.out)
    count = sum(p.numel() for p in model.parameters())
    print(f"wrote {args.out}: {model.config()}, {count} weights")


if __name__ == "__main__":
    main()
