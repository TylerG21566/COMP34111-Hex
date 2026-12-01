#!/bin/bash
# Builds the C++ agent to the path DevAgent.py launches: cpp_agent, next to
# this script. Paths are relative to this script, so it still works when this
# folder is renamed to GroupXYZ. For marked games, run it in the hex-build image.
#
#   bash build.sh               the bot runs the network with our own code (NetworkEvaluator)
#   HEX_AOTI=1 bash build.sh    also builds the AOTInductor evaluator, linked to the
#                               LibTorch of the installed PyTorch, and compiles
#                               EvalNetwork/weights/best.bin into best_aoti/
#
# To make AOTInductor the one marked games use, set AOTI_DEFAULT=1 below (the
# markers run plain "bash build.sh"), and EVALUATOR = "aoti" in DevAgent.py.
set -euo pipefail

AOTI_DEFAULT=0
aoti="${HEX_AOTI:-$AOTI_DEFAULT}"

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

sources=()
while IFS= read -r -d '' file; do
    sources+=("$file")
done < <(find "$here/TreeSearch/bot/src" "$here/TreeSearch/modes/VersusPlay" -name '*.cpp' -print0)

if [ "${#sources[@]}" -eq 0 ]; then
    echo "build.sh: no .cpp files in TreeSearch/bot/src or TreeSearch/modes/VersusPlay" >&2
    exit 1
fi

flags=(-std=c++20 -O3 -DNDEBUG -Wall -Wextra -pthread -I "$here/TreeSearch/bot/include")
# The marking machine is x86-64: never use -march=native (docs/GAME.md)
if [ "$(uname -m)" = "x86_64" ]; then
    flags+=(-march=x86-64-v3)
fi

libraries=()
if [ "$aoti" = "1" ]; then
    python="${PYTHON:-python3}"
    torch_dir="$("$python" -c 'import os, torch; print(os.path.dirname(torch.__file__))')"
    abi="$("$python" -c 'import torch; print(int(torch.compiled_with_cxx11_abi()))')"
    # LibTorch's headers are system headers here, so that their warnings are not ours
    flags+=(-DHEX_WITH_AOTI "-D_GLIBCXX_USE_CXX11_ABI=$abi"
            -isystem "$torch_dir/include" -isystem "$torch_dir/include/torch/csrc/api/include")
    if [ "$(uname -s)" = "Linux" ]; then
        libraries+=(-Wl,--no-as-needed)  # keep libtorch, which registers the CPU operators
    fi
    libraries+=(-L "$torch_dir/lib" "-Wl,-rpath,$torch_dir/lib" -ltorch -ltorch_cpu -lc10)
fi

# ${a[@]+...} because macOS's bash 3.2 treats an empty array as unset under set -u
"${CXX:-g++}" "${flags[@]}" -o "$here/cpp_agent" "${sources[@]}" ${libraries[@]+"${libraries[@]}"}
echo "built $here/cpp_agent"

if [ "$aoti" = "1" ]; then
    (cd "$here/EvalNetwork/training" &&
        "$python" aoti_export.py ../weights/best.bin ../weights/best_aoti)
fi
