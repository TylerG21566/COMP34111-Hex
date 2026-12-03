#pragma once

#include <cstdint>

#include "game/Board.h"

namespace hex {

// What a move looks like to the learned move ratings, from the side to move's
// point of view. patterns/train.cpp fits a weight to each value of each
// feature from MoHex's games; a move's rating is the product of its weights.
//
// The shapes are the cells round the move: each empty, the mover's, the
// opponent's, or off the board at a corner (off the board at a side counts
// as that side's owner's). Blue's moves are read with the board transposed,
// so that they look like Red's, and a shape and its 180-degree rotation are
// the same shape.
struct MoveFeatures {
    std::uint32_t shape12 = 0;  // the 6 cells next to the move and the 6 a bridge away
    std::uint16_t shape6 = 0;   // just the 6 next to it
    std::uint8_t local = 0;     // the opponent's last move: 0 next to it, 1 a bridge away, 2 further, 3 unknown
    std::uint8_t line = 0;      // rows from the mover's nearer side (0-4, capped) * 5 + rows from the other sides
};

constexpr int kShape6Values = 1 << 12;
constexpr int kLocalValues = 4;
constexpr int kLineValues = 25;

MoveFeatures moveFeatures(const Board& board, int cell);

// The learned rating of a move (above 0), from the weights in
// PatternWeights.cpp. A shape12 not seen often enough in training uses its
// shape6 weight instead.
float learnedRating(const MoveFeatures& features);

// Whether PatternWeights.cpp holds trained weights (not the all-1 placeholder)
bool haveLearnedWeights();

}  // namespace hex
