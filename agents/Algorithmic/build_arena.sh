#!/bin/bash
# Builds the arena program (TreeSearch/modes/Arena) next to this script.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
flags=(-std=c++20 -O3 -DNDEBUG -Wall -Wextra -pthread -I "$here/TreeSearch/bot/include")
if [ "$(uname -m)" = "x86_64" ]; then flags+=(-march=x86-64-v3); fi
sources=()
while IFS= read -r -d '' file; do sources+=("$file"); done < <(find "$here/TreeSearch/bot/src" -name '*.cpp' -print0)
"${CXX:-g++}" "${flags[@]}" -o "$here/arena" "${sources[@]}" "$here/TreeSearch/modes/Arena/main.cpp"
echo "built $here/arena"
