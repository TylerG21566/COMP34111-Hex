#include "evaluation/PlayoutEvaluator.h"

#include "evaluation/Patterns.h"

#include <algorithm>
#include <cstdlib>
#include <stdexcept>

#include "evaluation/UniformEvaluator.h"

namespace hex {

namespace {

// The six neighbours, in order around the cell: each is next to the ones
// before and after it. Two neighbours i - 1 and i + 1 form a bridge across
// the cell and neighbour i.
constexpr int kDx[] = {0, -1, -1, 0, 1, 1};
constexpr int kDy[] = {1, 1, 0, -1, -1, 0};

// Off-board neighbours: past Red's sides (row < 0 or > 10), past Blue's, or both
constexpr int kRedSide = -1, kBlueSide = -2, kCorner = -3;

struct Tables {
    // neighbour[cell][i]: a cell, or one of the off-board values above
    int neighbour[kCells][6];
    float centre[kCells];  // 1 at the centre, less towards the corners

    Tables() {
        for (int cell = 0; cell < kCells; ++cell) {
            const int x = cell / kSize, y = cell % kSize;
            for (int i = 0; i < 6; ++i) {
                const int nx = x + kDx[i], ny = y + kDy[i];
                const bool xIn = nx >= 0 && nx < kSize, yIn = ny >= 0 && ny < kSize;
                neighbour[cell][i] = xIn && yIn ? nx * kSize + ny
                                     : yIn      ? kRedSide
                                     : xIn      ? kBlueSide
                                                : kCorner;
            }
            const int dx = x - kSize / 2, dy = y - kSize / 2;
            const int distance = std::max({std::abs(dx), std::abs(dy), std::abs(dx + dy)});
            centre[cell] = 1.0f - 0.05f * static_cast<float>(distance);
        }
    }
};

const Tables& tables() {
    static const Tables t;
    return t;
}

// Who owns a neighbour: a side of the board belongs to the colour that connects it
template <typename Cells>
Colour owner(const Cells& cells, int neighbour) {
    if (neighbour >= 0) return cells[neighbour];
    return neighbour == kRedSide ? Colour::Red : neighbour == kBlueSide ? Colour::Blue : Colour::Empty;
}

// Whether `cell` (empty) is the other gap of a bridge of `owner`'s, after a
// stone of `intruder`'s in the gap through neighbour i
template <typename Cells>
bool bridgeGap(const Cells& cells, int cell, int i, Colour bridgeOwner, Colour intruder) {
    const int* n = tables().neighbour[cell];
    return n[i] >= 0 && cells[n[i]] == intruder && owner(cells, n[(i + 5) % 6]) == bridgeOwner &&
           owner(cells, n[(i + 1) % 6]) == bridgeOwner;
}

}  // namespace

Evaluation PlayoutEvaluator::evaluate(const Board& board) const {
    Evaluation evaluation;
    if (!options_.priors) {
        evaluation.policy.fill(1.0f);
        return evaluation;
    }
    if (options_.learned && haveLearnedWeights()) {
        for (int cell = 0; cell < kCells; ++cell) {
            if (board.isEmpty(cell)) evaluation.policy[cell] = learnedRating(moveFeatures(board, cell));
        }
        return evaluation;
    }
    const Tables& t = tables();
    const Colour me = board.toMove(), them = opposite(me);
    std::array<Colour, kCells> cells;
    for (int cell = 0; cell < kCells; ++cell) cells[cell] = board.at(cell);

    for (int cell = 0; cell < kCells; ++cell) {
        if (cells[cell] != Colour::Empty) continue;
        const int* n = t.neighbour[cell];
        bool near = false, makesBridge = false, urgent = false;
        for (int i = 0; i < 6; ++i) {
            near |= n[i] >= 0 && cells[n[i]] != Colour::Empty;
            // Saves my broken bridge, or cuts theirs
            urgent |= bridgeGap(cells, cell, i, me, them) || bridgeGap(cells, cell, i, them, me);
            // A bridge to one of my stones: both gaps (i and i + 1) empty
            const int a = n[i], b = n[(i + 1) % 6];
            if (a >= 0 && b >= 0 && cells[a] == Colour::Empty && cells[b] == Colour::Empty) {
                const int x = cell / kSize + kDx[i] + kDx[(i + 1) % 6];
                const int y = cell % kSize + kDy[i] + kDy[(i + 1) % 6];
                const bool xIn = x >= 0 && x < kSize, yIn = y >= 0 && y < kSize;
                makesBridge |= xIn && yIn && cells[x * kSize + y] == me;
            }
        }
        float rating = t.centre[cell];
        if (near) rating *= 2.0f;
        if (makesBridge) rating *= 2.0f;
        if (urgent) rating *= 20.0f;
        evaluation.policy[cell] = rating;
    }
    return evaluation;
}

float PlayoutEvaluator::playout(const Board& board, Rng& rng,
                                std::array<Colour, kCells>& filled) const {
    const Tables& t = tables();
    // The empty cells, with each one's place in the list, so a move made by a
    // pattern can be taken out of the list at once
    std::array<std::uint8_t, kCells> empty, place;
    int remaining = 0;
    for (int cell = 0; cell < kCells; ++cell) {
        filled[cell] = board.at(cell);
        if (filled[cell] == Colour::Empty) {
            place[cell] = static_cast<std::uint8_t>(remaining);
            empty[remaining++] = static_cast<std::uint8_t>(cell);
        }
    }

    Colour mover = board.toMove();
    int last = board.lastMove();
    while (remaining > 0) {
        int move = -1;
        if (options_.bridges && last >= 0) {
            // The opponent has just played into one of my bridges: play the other gap
            int choices[6], count = 0;
            for (int i = 0; i < 6; ++i) {
                const int* n = t.neighbour[last];
                if (n[i] >= 0 && filled[n[i]] == Colour::Empty &&
                    owner(filled, n[(i + 5) % 6]) == mover && owner(filled, n[(i + 1) % 6]) == mover) {
                    choices[count++] = n[i];
                }
            }
            if (count > 0) move = choices[count == 1 ? 0 : rng.below(count)];
        }
        if (move < 0) move = empty[rng.below(remaining)];

        // Take `move` out of the list: the last one fills its place
        const int at = place[move], moved = empty[--remaining];
        empty[at] = static_cast<std::uint8_t>(moved);
        place[moved] = static_cast<std::uint8_t>(at);

        filled[move] = mover;
        last = move;
        mover = opposite(mover);
    }

    // A full board has exactly one winner: see whether Red connects row 0 to row 10
    std::array<std::uint8_t, kCells> stack;
    std::array<bool, kCells> seen{};
    int size = 0;
    bool redWins = false;
    for (int y = 0; y < kSize; ++y) {
        if (filled[y] == Colour::Red) {
            seen[y] = true;
            stack[size++] = static_cast<std::uint8_t>(y);
        }
    }
    while (size > 0 && !redWins) {
        const int cell = stack[--size];
        redWins = cell / kSize == kSize - 1;
        for (const int next : t.neighbour[cell]) {
            if (next >= 0 && !seen[next] && filled[next] == Colour::Red) {
                seen[next] = true;
                stack[size++] = static_cast<std::uint8_t>(next);
            }
        }
    }
    return (redWins == (board.toMove() == Colour::Red)) ? 1.0f : -1.0f;
}

std::unique_ptr<Evaluator> makeEvaluator(const std::string& name) {
    if (name == "uniform") return std::make_unique<UniformEvaluator>();
    if (name.rfind("playout", 0) != 0) throw std::invalid_argument("unknown evaluator " + name);
    PlayoutOptions options;
    options.bridges = name.find("-nobridges") == std::string::npos;
    options.rave = name.find("-norave") == std::string::npos;
    options.priors = name.find("-nopriors") == std::string::npos;
    options.learned = name.find("-handset") == std::string::npos;
    return std::make_unique<PlayoutEvaluator>(options);
}

}  // namespace hex
