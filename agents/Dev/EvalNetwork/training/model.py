"""The Eval Networks. Change the layers as you like: export.py writes them to the
weights file, and the C++ bot reads them from there.

The ends must stay the same: INPUTS inputs, a value head that ends in Tanh with
1 output, and a policy head with CELLS outputs. export.py supports the layers
Linear, Conv2d (odd kernel, stride 1, "same" padding), BatchNorm2d straight
after a Conv2d, ResidualBlock, ReLU, Tanh and Flatten.

Two networks are provided:
  HexConvNet   convolutions with residual blocks, as in AlphaZero. The bot's
               network: HexConvNet() (see docs/Team/Network/Architecture.md)
  HexNet       fully connected layers
"""

import torch
from torch import nn

from encode import CELLS, INPUTS, PLANES, SIZE


class HexNet(nn.Module):
    def __init__(self, hidden: tuple[int, ...] = (64,)):
        """`hidden` is the size of each hidden layer."""
        super().__init__()
        self.hidden = tuple(hidden)
        layers = []
        size = INPUTS
        for width in self.hidden:
            layers += [nn.Linear(size, width), nn.ReLU()]
            size = width
        self.trunk = nn.Sequential(*layers)
        self.value_head = nn.Sequential(nn.Linear(size, 1), nn.Tanh())
        self.policy_head = nn.Sequential(nn.Linear(size, CELLS))

    def config(self) -> dict:
        return {"kind": "fully connected", "hidden": self.hidden}

    def forward(self, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns the values (batch) and the policy logits (batch, CELLS)."""
        features = self.trunk(inputs)
        return self.value_head(features).squeeze(-1), self.policy_head(features)


def conv_bn(in_channels: int, out_channels: int, kernel: int) -> list[nn.Module]:
    """A convolution that keeps the board size, then batch norm. export.py folds
    the batch norm into the convolution, so the C++ bot never runs it."""
    return [nn.Conv2d(in_channels, out_channels, kernel, padding=kernel // 2, bias=False),
            nn.BatchNorm2d(out_channels)]


class ResidualBlock(nn.Module):
    """output = input + body(input). Follow it with a ReLU, as in AlphaZero."""

    def __init__(self, channels: int, kernel: int = 3):
        super().__init__()
        self.body = nn.Sequential(*conv_bn(channels, channels, kernel), nn.ReLU(),
                                  *conv_bn(channels, channels, kernel))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.body(x)


class HexConvNet(nn.Module):
    """An AlphaZero-style network:

    trunk:        a `stem_kernel` x `stem_kernel` convolution, then `blocks`
                  residual blocks of `channels` channels (3x3 convolutions)
    value head:   1x1 convolution to 1 channel, then fully connected to 1 value
    policy head:  1x1 convolution to 1 channel: one logit per cell

    The first layer is 5x5 by default so that it sees all 6 bridge partners of
    each cell, not just 2 of them as a 3x3 kernel does.
    """

    def __init__(self, channels: int = 32, blocks: int = 4, value_hidden: int = 64,
                 stem_kernel: int = 5):
        super().__init__()
        self.channels, self.blocks, self.value_hidden = channels, blocks, value_hidden
        self.stem_kernel = stem_kernel
        layers = [*conv_bn(PLANES, channels, stem_kernel), nn.ReLU()]
        for _ in range(blocks):
            layers += [ResidualBlock(channels), nn.ReLU()]
        self.trunk = nn.Sequential(*layers)
        self.value_head = nn.Sequential(*conv_bn(channels, 1, 1), nn.ReLU(), nn.Flatten(),
                                        nn.Linear(CELLS, value_hidden), nn.ReLU(),
                                        nn.Linear(value_hidden, 1), nn.Tanh())
        self.policy_head = nn.Sequential(nn.Conv2d(channels, 1, 1), nn.Flatten())

    def config(self) -> dict:
        return {"kind": "convolutional", "channels": self.channels, "blocks": self.blocks,
                "value_hidden": self.value_hidden, "stem_kernel": self.stem_kernel}

    def forward(self, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Takes the flat inputs from encode() and returns the values (batch) and
        the policy logits (batch, CELLS)."""
        features = self.trunk(inputs.view(-1, PLANES, SIZE, SIZE))
        return self.value_head(features).squeeze(-1), self.policy_head(features)


def build_model(config: dict) -> nn.Module:
    """The network that config() describes."""
    config = dict(config)
    kind = config.pop("kind", "fully connected")
    if kind == "fully connected":
        return HexNet(tuple(config["hidden"]))
    if kind == "convolutional":
        config.setdefault("stem_kernel", 3)  # checkpoints from before stem_kernel were 3x3
        return HexConvNet(**config)
    raise ValueError(f"unknown kind of network: {kind}")


def save_checkpoint(model: nn.Module, path) -> None:
    torch.save({"config": model.config(), "model": model.state_dict()}, path)


def load_checkpoint(path) -> nn.Module:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    # checkpoints from before convolutions only stored the hidden sizes
    config = checkpoint.get("config", {"hidden": checkpoint.get("hidden")})
    model = build_model(config)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model
