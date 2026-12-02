#!/bin/bash
# Builds the training programs: selfplay and arena, next to this script.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
flags=(-std=c++20 -O3 -DNDEBUG -Wall -Wextra -pthread -I "$here/TreeSearch/bot/include")
if [ "$(uname -m)" = "x86_64" ]; then flags+=(-march=x86-64-v3); fi
sources=()
while IFS= read -r -d '' file; do sources+=("$file"); done < <(find "$here/TreeSearch/bot/src" -name '*.cpp' -print0)
for program in selfplay:SelfPlay arena:Arena; do
    "${CXX:-g++}" "${flags[@]}" -o "$here/${program%%:*}" "${sources[@]}" "$here/TreeSearch/modes/${program#*:}/main.cpp"
    echo "built $here/${program%%:*}"
done
