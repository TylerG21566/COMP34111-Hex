#pragma once

#include <array>

#include "game/Board.h"

namespace hex {

struct Evaluation {
    // Expected result for the side to move: -1 (loss) to 1 (win).
    float value = 0.0f;
    // How promising each cell is, all >= 0. The search ignores occupied cells
    // and normalises the rest, so this need not sum to 1.
    std::array<float, kCells> policy{};
};

class PlayoutEvaluator;

// Scores positions for the search. The search calls evaluate() from several
// threads at once, so it must not change shared state.
class Evaluator {
public:
    virtual ~Evaluator() = default;
    virtual Evaluation evaluate(const Board& board) const = 0;
    // Not null if the search should score positions with random playouts
    virtual const PlayoutEvaluator* playouts() const { return nullptr; }
};

}  // namespace hex
