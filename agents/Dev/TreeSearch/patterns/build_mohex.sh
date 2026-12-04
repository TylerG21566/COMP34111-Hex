#!/bin/bash
# Downloads and builds MoHex 2.0 (Benzene), for mohex_games.py and vs_mohex.py.
#
#   bash build_mohex.sh [folder = ./benzene]
#
# The binary ends up at <folder>/build/src/mohex/mohex. Keep the folder: the
# binary reads its data files from <folder>/share.
#
# Needs cmake, a C++ compiler, Boost (thread, system, filesystem,
# program_options, date_time) and Berkeley DB. For example:
#   macOS:  brew install cmake boost berkeley-db
#   Ubuntu: sudo apt install cmake libboost-all-dev libdb-dev libdb++-dev
#   HPC without root: try `module load cmake boost` and look for a db module,
#     or use conda: conda create -n mohex -c conda-forge cmake boost-cpp libdb
#     && conda activate mohex (this script then finds them through $CONDA_PREFIX;
#     keep the environment active when running MoHex, or set LD_LIBRARY_PATH to
#     $CONDA_PREFIX/lib, so that it finds the libraries)
set -euo pipefail

folder="${1:-benzene}"
if [ ! -d "$folder" ]; then
    git clone https://github.com/cgao3/benzene-vanilla-cmake.git "$folder"
fi
cd "$folder"

# Newer Boost removed two old filesystem functions: use their replacements
sed -i.bak -e 's/\.branch_path()/.parent_path()/g' \
           -e 's/p\.normalize();/p = p.lexically_normal();/g' src/util/Misc.cpp

# Where Boost and Berkeley DB are, if not in the usual places. Benzene's
# CMakeLists.txt sets its own compiler flags, so they go in the compiler's
# environment variables instead.
prefixes=()
[ -n "${CONDA_PREFIX:-}" ] && prefixes+=("$CONDA_PREFIX")
if command -v brew > /dev/null; then
    prefixes+=("$(brew --prefix boost)" "$(brew --prefix berkeley-db)")
fi
path=""
for p in ${prefixes[@]+"${prefixes[@]}"}; do
    export CPATH="$p/include${CPATH:+:$CPATH}"
    export LIBRARY_PATH="$p/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
    path+="${path:+;}$p"
done

mkdir -p build
cd build
cmake .. -DCMAKE_PREFIX_PATH="$path"
make -j"$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)" mohex
echo "built $(pwd)/src/mohex/mohex"
