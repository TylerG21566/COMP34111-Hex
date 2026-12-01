"""Compiles a weights file into a folder that the C++ bot's AotiEvaluator runs,
using PyTorch's AOTInductor (an alternative to the bot's own network code).

    python3 aoti_export.py WEIGHTS.bin OUT_FOLDER

build.sh runs this when built with HEX_AOTI=1, because the folder holds a
compiled shared library: it must be built on the machine (and in the image)
that plays. The folder is unpacked from a .pt2 package, so that the bot does not
have to unpack it into /tmp when it starts.

The network is read back from WEIGHTS.bin (see load_network in export.py), so
the weights file stays the one copy of the network for both evaluators.
"""

import argparse
import os
import platform
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

# Inductor picks the SIMD instructions of the machine it compiles on. Pin them
# to AVX2, which the marking machine has, as build.sh's -march=x86-64-v3 does.
if platform.machine().lower() in ("x86_64", "amd64"):
    os.environ.setdefault("ATEN_CPU_CAPABILITY", "avx2")

import torch  # noqa: E402

from encode import INPUTS  # noqa: E402
from export import load_network  # noqa: E402

TOLERANCE = 1e-4


def main() -> int:
    parser = argparse.ArgumentParser(description="Compile a weights file with AOTInductor.")
    parser.add_argument("weights", help="a weights file written by export.py")
    parser.add_argument("out", help="the folder to write (replaced if it exists)")
    args = parser.parse_args()

    torch.manual_seed(0)
    model = load_network(args.weights)
    example = torch.zeros(1, INPUTS)
    out = Path(args.out)
    with tempfile.TemporaryDirectory() as folder:
        exported = torch.export.export(model, (example,))
        package = torch._inductor.aoti_compile_and_package(
            exported, package_path=str(Path(folder) / "network.pt2"))

        # The compiled network must give the same outputs as the weights file
        compiled = torch._inductor.aoti_load_package(package)
        with torch.inference_mode():
            for _ in range(20):
                inputs = (torch.rand(1, INPUTS) < 0.3).float()
                expected, got = model(inputs), compiled(inputs)
                difference = max((e - g).abs().max().item() for e, g in zip(expected, got))
                if difference > TOLERANCE:
                    print(f"aoti_export: compiled network differs by {difference:.1e}", file=sys.stderr)
                    return 1

        # Unpack next to the old folder, then swap, so a bot never sees half a folder
        unpacked = out.with_name(out.name + ".tmp")
        shutil.rmtree(unpacked, ignore_errors=True)
        with zipfile.ZipFile(package) as archive:
            archive.extractall(unpacked)
    shutil.rmtree(out, ignore_errors=True)
    unpacked.rename(out)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
