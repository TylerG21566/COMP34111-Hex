#include "game/Inferior.h"

#include <array>

namespace hex {

namespace {

// A neighbour, as seen by the dead cell check
enum Look : int { kEmpty = 0, kRed = 1, kBlue = 2, kBlocked = 3 };  // blocked: an off-board corner

// The six neighbours in order round the cell: each is next to the one after it
constexpr int kDx[] = {0, -1, -1, 0, 1, 1};
constexpr int kDy[] = {1, 1, 0, -1, -1, 0};

// Each cell's neighbours in that order: a cell, or -1 - Look for off the board
struct Neighbours {
    std::array<std::array<int, 6>, kCells> of;

    Neighbours() {
        for (int cell = 0; cell < kCells; ++cell) {
            const int x = cell / kSize, y = cell % kSize;
            for (int i = 0; i < 6; ++i) {
                const int nx = x + kDx[i], ny = y + kDy[i];
                const bool offX = nx < 0 || nx >= kSize, offY = ny < 0 || ny >= kSize;
                // Off the top or bottom is Red's side, off the left or right Blue's;
                // off both is a corner, which neither side may count on
                of[cell][i] = offX && offY ? -1 - kBlocked
                              : offX       ? -1 - kRed
                              : offY       ? -1 - kBlue
                                           : nx * kSize + ny;
            }
        }
    }
};

// Whether a stone of `own` at the cell joins nothing that is not joined
// already: any two neighbours it could link (not the opponent's) are next to
// each other, or one way round between them is all `own`
bool useless(const std::array<int, 6>& look, int own) {
    for (int i = 0; i < 6; ++i) {
        if (look[i] != kEmpty && look[i] != own) continue;
        for (int j = i + 2; j < 6; ++j) {
            if (j - i == 5) continue;  // next to each other, round the end
            if (look[j] != kEmpty && look[j] != own) continue;
            bool inside = true, outside = true;
            for (int k = i + 1; k < j; ++k) inside &= look[k] == own;
            for (int k = j + 1; k < i + 6; ++k) outside &= look[k % 6] == own;
            if (!inside && !outside) return false;
        }
    }
    return true;
}

// Whether a cell is dead, for each of the 4^6 neighbourhoods
struct DeadTable {
    std::array<bool, 4096> dead;

    DeadTable() {
        for (int code = 0; code < 4096; ++code) {
            std::array<int, 6> look;
            for (int i = 0; i < 6; ++i) look[i] = code >> (2 * i) & 3;
            dead[code] = useless(look, kRed) && useless(look, kBlue);
        }
    }
};

const Neighbours kNeighbours;
const DeadTable kDead;

class Analysis {
public:
    explicit Analysis(const Board& board) : board_(board) {}

    InferiorResult run() {
        bool changed = true;
        while (changed) {
            changed = false;
            for (int cell = 0; cell < kCells; ++cell) {
                if (board_.isEmpty(cell) && dead(cell)) {
                    board_.fill(cell, majority(cell));
                    changed = true;
                }
            }
            for (int a = 0; a < kCells; ++a) {
                if (!board_.isEmpty(a)) continue;
                for (int b : kNeighbours.of[a]) {
                    if (b <= a || !board_.isEmpty(b)) continue;
                    for (Colour colour : {Colour::Red, Colour::Blue}) {
                        if (captures(a, b, colour)) {
                            board_.fill(a, colour);
                            board_.fill(b, colour);
                            changed = true;
                            break;
                        }
                    }
                    if (!board_.isEmpty(a)) break;
                }
            }
        }
        InferiorResult result{board_, {}};
        for (int cell = 0; cell < kCells; ++cell) result.moves[cell] = board_.isEmpty(cell);
        return result;
    }

private:
    bool dead(int cell) const {
        int code = 0;
        for (int i = 0; i < 6; ++i) {
            const int n = kNeighbours.of[cell][i];
            const int look = n < 0 ? -1 - n : static_cast<int>(board_.at(n));
            code |= look << (2 * i);
        }
        return kDead.dead[code];
    }

    // Whether `colour` captures the empty cells a and b: an opponent stone on
    // either is dead once `colour` takes the other
    bool captures(int a, int b, Colour colour) {
        board_.fill(b, colour);
        const bool aDies = dead(a);
        board_.fill(b, Colour::Empty);
        if (!aDies) return false;
        board_.fill(a, colour);
        const bool bDies = dead(b);
        board_.fill(a, Colour::Empty);
        return bDies;
    }

    // A dead cell's colour does not matter: give it the one round it most
    Colour majority(int cell) const {
        int red = 0, blue = 0;
        for (int n : kNeighbours.of[cell]) {
            const Colour c = n >= 0 ? board_.at(n) : n == -1 - kRed ? Colour::Red
                             : n == -1 - kBlue ? Colour::Blue : Colour::Empty;
            red += c == Colour::Red;
            blue += c == Colour::Blue;
        }
        return blue > red ? Colour::Blue : Colour::Red;
    }

    Board board_;
};

}  // namespace

InferiorResult inferiorCells(const Board& board) { return Analysis(board).run(); }

}  // namespace hex
