#include "game/Opening.h"

#include <array>
#include <cstdint>

namespace hex {

namespace {

// 1 = swap as Blue (from 8-thread playout search across all 61 unique openings)
constexpr std::array<std::uint8_t, kCells> kSwapTable = {
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1,
    0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0,
    0, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0,
    0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0,
    0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0,
    0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0,
    0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0,
    0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0,
    1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
};

}  // namespace

bool shouldSwapOpening(const Board& board) {
    int stone = -1;
    for (int cell = 0; cell < kCells; ++cell) {
        if (board.isEmpty(cell)) continue;
        if (stone >= 0) return false;
        stone = cell;
    }
    return stone >= 0 && kSwapTable[stone] != 0;
}

}  // namespace hex
