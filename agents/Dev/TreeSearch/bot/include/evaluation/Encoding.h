#pragma once

#include <array>

#include "evaluation/Network.h"
#include "game/Board.h"

namespace hex {

// How every network sees the board, whichever evaluator runs it. Must match
// EvalNetwork/training/encode.py: test_match.py checks this.
//
// The network always sees the board as the player who connects top to bottom:
// for Blue the board is mirrored along its diagonal, so it only has to learn
// one side.

// Where the network sees `cell`. Mirroring twice changes nothing, so this also
// converts back.
int networkCell(int cell, Colour toMove);

// Writes the network inputs for `board` (Network::kInputs values) to `input`
void encodeBoard(const Board& board, float* input);

// Turns the network's policy for the side to move, in network cells, into the
// policy of each board cell
std::array<float, kCells> boardPolicy(const float* networkPolicy, Colour toMove);

// Turns logits into probabilities that sum to 1, in place
void softmax(float* values, int count);

}  // namespace hex
