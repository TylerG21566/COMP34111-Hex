#!/bin/bash
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
flags=(-std=c++20 -O3 -DNDEBUG -Wall -Wextra -pthread -I "$here/TreeSearch/bot/include")
if [ "$(uname -m)" = "x86_64" ]; then flags+=(-march=x86-64-v3); fi
mapfile -t sources < <(find "$here/TreeSearch/bot/src" -name '*.cpp')
"${CXX:-g++}" "${flags[@]}" -o "$here/selfplay" "${sources[@]}" "$here/TreeSearch/modes/SelfPlay/main.cpp"
echo "built $here/selfplay"