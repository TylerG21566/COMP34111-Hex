#include "game/Connections.h"

#include <array>
#include <bit>
#include <cstdint>

namespace hex {

namespace {

// A set of cells, as two 64-bit words
struct Cells {
    std::uint64_t word[2] = {0, 0};

    void add(int cell) { word[cell >> 6] |= 1ull << (cell & 63); }
    Cells operator&(const Cells& o) const { return {{word[0] & o.word[0], word[1] & o.word[1]}}; }
    Cells operator|(const Cells& o) const { return {{word[0] | o.word[0], word[1] | o.word[1]}}; }
    Cells without(const Cells& o) const { return {{word[0] & ~o.word[0], word[1] & ~o.word[1]}}; }
    int count() const { return std::popcount(word[0]) + std::popcount(word[1]); }
    // The first two cells, for a link that needs two
    Cells firstTwo() const {
        Cells result, rest = *this;
        for (int i = 0; i < 2; ++i) {
            const int w = rest.word[0] ? 0 : 1;
            const std::uint64_t lowest = rest.word[w] & -rest.word[w];
            result.word[w] |= lowest;
            rest.word[w] &= ~lowest;
        }
        return result;
    }
};

constexpr int kDx[] = {0, 0, -1, -1, 1, 1};
constexpr int kDy[] = {-1, 1, 0, 1, -1, 0};

// How far `cell` is along the direction `colour` connects: 0 to kSize - 1
int along(int cell, Colour colour) { return colour == Colour::Red ? cell / kSize : cell % kSize; }

struct Group {
    Cells liberties;              // empty cells next to the group
    bool touchesFirst = false;    // has a stone on row (or column) 0
    bool touchesLast = false;     // ... or kSize - 1
};

class Finder {
public:
    // `extra`, if not -1, is an empty cell to treat as a stone of `colour`
    Finder(const Board& board, Colour colour, int extra = -1) {
        std::array<Colour, kCells> cells;
        for (int cell = 0; cell < kCells; ++cell) cells[cell] = board.at(cell);
        if (extra >= 0) cells[extra] = colour;

        // Label the groups, and the empty cells on each side's first row
        std::array<int, kCells>& group = group_;
        group.fill(-1);
        for (int start = 0; start < kCells; ++start) {
            if (cells[start] != colour || group[start] >= 0) continue;
            Group& g = groups_[count_];
            std::array<int, kCells> stack;
            int size = 0;
            stack[size++] = start;
            group[start] = count_;
            while (size > 0) {
                const int cell = stack[--size];
                g.touchesFirst |= along(cell, colour) == 0;
                g.touchesLast |= along(cell, colour) == kSize - 1;
                const int x = cell / kSize, y = cell % kSize;
                for (int i = 0; i < 6; ++i) {
                    const int nx = x + kDx[i], ny = y + kDy[i];
                    if (nx < 0 || nx >= kSize || ny < 0 || ny >= kSize) continue;
                    const int next = nx * kSize + ny;
                    if (cells[next] == Colour::Empty) {
                        g.liberties.add(next);
                    } else if (cells[next] == colour && group[next] < 0) {
                        group[next] = count_;
                        stack[size++] = next;
                    }
                }
            }
            ++count_;
        }
        for (int cell = 0; cell < kCells; ++cell) {
            if (cells[cell] != Colour::Empty) continue;
            if (along(cell, colour) == 0) firstRow_.add(cell);
            if (along(cell, colour) == kSize - 1) lastRow_.add(cell);
        }
    }

    // The cells the connection found relies on
    Cells carrier;

    // Whether the stone at `cell` is in a group that touches both sides
    bool joinsSides(int cell) const {
        const Group& g = groups_[group_[cell]];
        return g.touchesFirst && g.touchesLast;
    }

    bool connected() {
        // A depth-first search from the first side, over groups, taking each
        // link's two cells as it goes. Each group is tried once, so this can
        // miss a chain that a different choice of cells would allow.
        for (int g = 0; g < count_; ++g) {
            if (seen_[g]) continue;
            Cells cells;
            if (!link(groups_[g].touchesFirst, groups_[g].liberties & firstRow_, Cells{}, cells)) continue;
            seen_[g] = true;
            if (from(g, cells)) return true;
        }
        return false;
    }

private:
    // Whether a link is solid, or has two free cells: if so, adds them to `used`
    static bool link(bool solid, const Cells& carrier, const Cells& used, Cells& result) {
        if (solid) {
            result = used;
            return true;
        }
        const Cells free = carrier.without(used);
        if (free.count() < 2) return false;
        result = used | free.firstTwo();
        return true;
    }

    bool from(int g, const Cells& used) {
        Cells after;
        if (link(groups_[g].touchesLast, groups_[g].liberties & lastRow_, used, after)) {
            carrier = after;
            return true;
        }
        for (int h = 0; h < count_; ++h) {
            if (seen_[h]) continue;
            if (!link(false, groups_[g].liberties & groups_[h].liberties, used, after)) continue;
            seen_[h] = true;
            if (from(h, after)) return true;
        }
        return false;
    }

    std::array<Group, kCells> groups_{};
    std::array<int, kCells> group_;  // each stone's group, or -1
    std::array<bool, kCells> seen_{};
    int count_ = 0;
    Cells firstRow_, lastRow_;
};

}  // namespace

namespace {

std::bitset<kCells> toBitset(const Cells& cells) {
    std::bitset<kCells> result;
    for (int cell = 0; cell < kCells; ++cell) {
        if (cells.word[cell >> 6] >> (cell & 63) & 1) result.set(cell);
    }
    return result;
}

}  // namespace

bool hasVirtualConnection(const Board& board, Colour colour, std::bitset<kCells>* carrier) {
    Finder finder(board, colour);
    if (!finder.connected()) return false;
    if (carrier != nullptr) *carrier = toBitset(finder.carrier);
    return true;
}

std::bitset<kCells> winsAtOnce(const Board& board, Colour colour) {
    std::bitset<kCells> result;
    for (int cell = 0; cell < kCells; ++cell) {
        if (board.isEmpty(cell) && Finder(board, colour, cell).joinsSides(cell)) result.set(cell);
    }
    return result;
}

std::bitset<kCells> mustPlay(const Board& board) {
    const Colour opponent = opposite(board.toMove());
    Cells must;
    for (int cell = 0; cell < kCells; ++cell) {
        if (board.isEmpty(cell)) must.add(cell);
    }
    for (int key = 0; key < kCells; ++key) {
        if (!board.isEmpty(key)) continue;
        Finder finder(board, opponent, key);
        if (!finder.connected()) continue;
        Cells threat = finder.carrier;
        threat.add(key);
        must = must & threat;
        if (must.count() == 0) break;
    }
    return toBitset(must);
}

}  // namespace hex
