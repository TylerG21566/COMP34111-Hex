#include "evaluation/Patterns.h"

#include <algorithm>
#include <array>

namespace hex {

// Defined in PatternWeights.cpp, which patterns/train.cpp writes
namespace learned {
extern const bool kTrained;
extern const int kShape12Count;
extern const std::uint32_t kShape12Keys[];  // sorted
extern const float kShape12Gammas[];
extern const float kShape6Gammas[kShape6Values];
extern const float kLocalGammas[kLocalValues];
extern const float kLineGammas[kLineValues];
}  // namespace learned

namespace {

// The 6 cells next to a cell, in order round it, then the 6 a bridge away.
// Cell i + 3 (within each 6) is cell i turned 180 degrees.
constexpr int kDx[12] = {0, -1, -1, 0, 1, 1, -1, -2, -1, 1, 2, 1};
constexpr int kDy[12] = {1, 1, 0, -1, -1, 0, 2, 1, -1, -2, -1, 1};

enum State : std::uint32_t { kEmpty = 0, kOwn = 1, kOpponent = 2, kCorner = 3 };

std::uint32_t rotated(const std::array<std::uint32_t, 12>& state, int count) {
    std::uint32_t code = 0;
    for (int i = 0; i < count; ++i) {
        const int from = (i < 6 ? 0 : 6) + (i % 6 + 3) % 6;
        code |= state[from] << (2 * i);
    }
    return code;
}

std::uint32_t plain(const std::array<std::uint32_t, 12>& state, int count) {
    std::uint32_t code = 0;
    for (int i = 0; i < count; ++i) code |= state[i] << (2 * i);
    return code;
}

}  // namespace

MoveFeatures moveFeatures(const Board& board, int cell) {
    const Colour own = board.toMove();
    const bool red = own == Colour::Red;
    const int x = cell / kSize, y = cell % kSize;

    std::array<std::uint32_t, 12> state;
    for (int i = 0; i < 12; ++i) {
        // Blue reads the board transposed
        const int nx = x + (red ? kDx[i] : kDy[i]), ny = y + (red ? kDy[i] : kDx[i]);
        const bool offX = nx < 0 || nx >= kSize, offY = ny < 0 || ny >= kSize;
        if (offX && offY) {
            state[i] = kCorner;
        } else if (offX || offY) {
            // Off the top or bottom is Red's side, off the left or right Blue's
            state[i] = offX == red ? kOwn : kOpponent;
        } else {
            const Colour c = board.at(nx * kSize + ny);
            state[i] = c == Colour::Empty ? kEmpty : c == own ? kOwn : kOpponent;
        }
    }

    MoveFeatures features;
    features.shape12 = std::min(plain(state, 12), rotated(state, 12));
    features.shape6 = static_cast<std::uint16_t>(std::min(plain(state, 6), rotated(state, 6)));

    const int last = board.lastMove();
    features.local = 3;
    if (last >= 0) {
        const int dx = last / kSize - x, dy = last % kSize - y;
        features.local = 2;
        for (int i = 0; i < 12; ++i) {
            if (dx == kDx[i] && dy == kDy[i]) features.local = i < 6 ? 0 : 1;
        }
    }

    const int along = red ? x : y, across = red ? y : x;
    const int toOwn = std::min({along, kSize - 1 - along, 4});
    const int toOther = std::min({across, kSize - 1 - across, 4});
    features.line = static_cast<std::uint8_t>(toOwn * 5 + toOther);
    return features;
}

float learnedRating(const MoveFeatures& f) {
    const std::uint32_t* end = learned::kShape12Keys + learned::kShape12Count;
    const std::uint32_t* found = std::lower_bound(learned::kShape12Keys, end, f.shape12);
    const float shape = found != end && *found == f.shape12
                            ? learned::kShape12Gammas[found - learned::kShape12Keys]
                            : learned::kShape6Gammas[f.shape6];
    return shape * learned::kLocalGammas[f.local] * learned::kLineGammas[f.line];
}

bool haveLearnedWeights() { return learned::kTrained; }

}  // namespace hex
