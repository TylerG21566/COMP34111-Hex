#include "evaluation/Encoding.h"

#include <algorithm>
#include <cmath>

namespace hex {

int networkCell(int cell, Colour toMove) {
    if (toMove == Colour::Red) return cell;
    return (cell % kSize) * kSize + cell / kSize;  // mirroring swaps row and column
}

void encodeBoard(const Board& board, float* input) {
    const Colour me = board.toMove();
    std::fill(input, input + 2 * kCells, 0.0f);
    std::fill(input + 2 * kCells, input + Network::kInputs, 1.0f);  // plane 2: the board
    for (int cell = 0; cell < kCells; ++cell) {
        if (board.isEmpty(cell)) continue;
        const int plane = board.at(cell) == me ? 0 : 1;
        input[plane * kCells + networkCell(cell, me)] = 1.0f;
    }
}

std::array<float, kCells> boardPolicy(const float* networkPolicy, Colour toMove) {
    std::array<float, kCells> policy;
    for (int cell = 0; cell < kCells; ++cell) policy[cell] = networkPolicy[networkCell(cell, toMove)];
    return policy;
}

void softmax(float* values, int count) {
    // Subtracting the largest logit keeps exp() from overflowing
    const float largest = *std::max_element(values, values + count);
    float total = 0.0f;
    for (int i = 0; i < count; ++i) {
        values[i] = std::exp(values[i] - largest);
        total += values[i];
    }
    for (int i = 0; i < count; ++i) values[i] /= total;
}

}  // namespace hex
