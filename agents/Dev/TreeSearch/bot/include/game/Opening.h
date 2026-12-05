#pragma once

#include "game/Board.h"

namespace hex {

constexpr int kOpeningCell = 2 * kSize + 4;  // ~50/50 in self-play, fine whether swapped or kept

bool shouldSwapOpening(const Board& board);

}  // namespace hex
