#!/bin/bash
# Learns the bot's move ratings from MoHex's games, then rebuilds the bot.
#
#   bash train_patterns.sh [total games = 2000] [MoHex processes = 4]
#
# 1. MoHex plays itself until the games file holds the total asked for. Games
#    are saved as they finish: stop with Ctrl-C and run again to carry on. A
#    total no higher than the games already made skips this step.
# 2. The trainer fits the ratings and writes them into PatternWeights.cpp.
#    Check the "test" line: "top move" should rise as the games increase.
# 3. The bot (cpp_agent) is rebuilt with them.
#
# Use 4 processes while using the laptop, 12 when away. Set MOHEX to use a
# MoHex binary other than the one built in ../../../tools/benzene.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$here"

games="${1:-5000}"
processes="${2:-4}"
mohex="${MOHEX:-../../../tools/benzene/build/src/mohex/mohex}"
data=TreeSearch/patterns/data/mohex_games.jsonl

python3 TreeSearch/patterns/mohex_games.py "$mohex" "$data" --games "$games" --processes "$processes"

sources=()
while IFS= read -r -d '' file; do sources+=("$file"); done < <(find TreeSearch/bot/src -name '*.cpp' -print0)
"${CXX:-g++}" -std=c++20 -O3 -I TreeSearch/bot/include -o train TreeSearch/patterns/train.cpp "${sources[@]}"
./train "$data" TreeSearch/bot/src/evaluation/PatternWeights.cpp 20 30

bash build.sh
