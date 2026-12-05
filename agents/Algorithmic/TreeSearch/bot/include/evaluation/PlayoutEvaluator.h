#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>

#include "evaluation/Evaluator.h"

namespace hex {

// A small, fast random number generator (SplitMix64), one per search thread
class Rng {
public:
    explicit Rng(std::uint64_t seed) : state_(seed) {}
    std::uint64_t next() {
        std::uint64_t z = (state_ += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    // 0 to n - 1
    int below(int n) { return static_cast<int>(((next() >> 32) * static_cast<std::uint64_t>(n)) >> 32); }

private:
    std::uint64_t state_;
};

struct PlayoutOptions {
    bool bridges = true;  // in playouts, answer a move into a bridge
    bool rave = true;     // the search keeps RAVE statistics
    bool priors = true;   // rate moves by patterns, not all the same
    bool learned = true;  // ... by the learned ratings (evaluation/Patterns.h) if trained, not hand-set ones
};

// Scores positions as MoHex did: the search plays random
// games to the end from each new position (playouts) and keeps RAVE
// statistics, and evaluate() rates moves by patterns: learned from MoHex's
// games, or hand-set (centre, next to a stone, bridges).
class PlayoutEvaluator : public Evaluator {
public:
    explicit PlayoutEvaluator(PlayoutOptions options = {}) : options_(options) {}

    // Value 0 (the search uses playouts) and each empty cell's rating
    Evaluation evaluate(const Board& board) const override;
    const PlayoutEvaluator* playouts() const override { return this; }

    // Fills the board with random moves, starting with the side to move, and
    // writes the full board to `filled`. Returns +1 if the side to move
    // connects, -1 if not.
    float playout(const Board& board, Rng& rng, std::array<Colour, kCells>& filled) const;

    const PlayoutOptions& options() const { return options_; }

private:
    PlayoutOptions options_;
};

// The evaluator called `name`: "playout" (add -nobridges, -norave or
// -nopriors to turn parts off, or -handset for the hand-set move ratings),
// or "uniform" (no playouts, solver only).
// Throws std::invalid_argument for any other name.
std::unique_ptr<Evaluator> makeEvaluator(const std::string& name);

}  // namespace hex
