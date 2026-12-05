#include "game/HSearch.h"

#include <array>
#include <bit>
#include <cstdint>
#include <queue>
#include <vector>

namespace hex {

namespace {

// Limits that keep the search fast: connections kept per pair of points, and
// connections added in all
constexpr int kMaxFull = 4;
constexpr int kMaxSemi = 8;
constexpr int kMaxAdded = 100000;

// A set of cells, as two 64-bit words
struct Cells {
    std::uint64_t w[2] = {0, 0};

    static Cells of(int cell) {
        Cells c;
        c.w[cell >> 6] = 1ull << (cell & 63);
        return c;
    }
    bool has(int cell) const { return w[cell >> 6] >> (cell & 63) & 1; }
    bool empty() const { return (w[0] | w[1]) == 0; }
    int count() const { return std::popcount(w[0]) + std::popcount(w[1]); }
    bool meets(const Cells& o) const { return ((w[0] & o.w[0]) | (w[1] & o.w[1])) != 0; }
    bool within(const Cells& o) const { return (w[0] & ~o.w[0]) == 0 && (w[1] & ~o.w[1]) == 0; }
    Cells operator|(const Cells& o) const { return {{w[0] | o.w[0], w[1] | o.w[1]}}; }
    Cells operator&(const Cells& o) const { return {{w[0] & o.w[0], w[1] & o.w[1]}}; }
    bool operator!=(const Cells& o) const { return w[0] != o.w[0] || w[1] != o.w[1]; }
};

constexpr int kDx[] = {0, 0, -1, -1, 1, 1};
constexpr int kDy[] = {-1, 1, 0, 1, -1, 0};

int along(int cell, Colour colour) { return colour == Colour::Red ? cell / kSize : cell % kSize; }

// At most kCells empty cells and groups, and two sides
constexpr int kMaxPoints = kCells + 2;

struct Pair {
    std::uint32_t stamp = 0;  // the search this pair was last used in: else empty
    std::uint8_t full = 0, semi = 0;
    std::array<Cells, kMaxFull> fulls;
    std::array<Cells, kMaxSemi> semis;
};

class HSearcher {
public:
    HSearchResult run(const Board& board, Colour colour) {
        ++stamp_;
        if (stamp_ == 0) {  // wrapped round: clear the old stamps
            for (Pair& p : pairs_) p.stamp = 0;
            stamp_ = 1;
        }
        setUp(board, colour);
        // Smallest carriers first, so that the tightest connections are found
        // first and looser ones are dropped as redundant
        while (!queue_.empty() && added_ < kMaxAdded) {
            const Work work = queue_.top();
            queue_.pop();
            const Pair& p = pair(work.a, work.b);
            bool kept = false;  // skip it if it has been dropped since
            for (int i = 0; i < p.full && !kept; ++i) kept = !(p.fulls[i] != work.carrier);
            if (kept) andRule(work.a, work.b, work.carrier);
        }

        HSearchResult result;
        const Pair& sides = pair(first_, last_);
        if (sides.full > 0) {
            result.connected = true;
            int best = 0;
            for (int i = 1; i < sides.full; ++i) {
                if (sides.fulls[i].count() < sides.fulls[best].count()) best = i;
            }
            result.carrier = toBitset(sides.fulls[best]);
        }
        Cells must = empty_;
        for (int i = 0; i < sides.semi; ++i) must = must & sides.semis[i];
        result.mustPlay = toBitset(must);
        return result;
    }

private:
    struct Work {
        int a, b;
        Cells carrier;
        int size;
        bool operator<(const Work& o) const { return size > o.size; }  // smallest on top
    };

    Pair& pair(int a, int b) {
        if (a > b) std::swap(a, b);
        Pair& p = pairs_[a * kMaxPoints + b];
        if (p.stamp != stamp_) {
            p.stamp = stamp_;
            p.full = p.semi = 0;
        }
        return p;
    }

    void setUp(const Board& board, Colour colour) {
        queue_ = {};
        added_ = 0;
        count_ = 0;
        empty_ = Cells{};
        partners_.fill({0, 0});

        // Points: each empty cell, each group of `colour`, and the two sides
        std::array<int, kCells> point;
        point.fill(-1);
        for (int cell = 0; cell < kCells; ++cell) {
            if (board.at(cell) == Colour::Empty) {
                point[cell] = count_;
                cellOf_[count_] = cell;
                isStone_[count_++] = false;
                empty_ = empty_ | Cells::of(cell);
            } else if (board.at(cell) == colour && point[cell] < 0) {
                // A new group: label all of it
                const int id = count_++;
                cellOf_[id] = -1;
                isStone_[id] = true;
                std::array<int, kCells> stack;
                int size = 0;
                stack[size++] = cell;
                point[cell] = id;
                while (size > 0) {
                    const int c = stack[--size];
                    forNeighbours(c, [&](int n) {
                        if (board.at(n) == colour && point[n] < 0) {
                            point[n] = id;
                            stack[size++] = n;
                        }
                    });
                }
            }
        }
        first_ = count_++;
        last_ = count_++;
        cellOf_[first_] = cellOf_[last_] = -1;
        isStone_[first_] = isStone_[last_] = false;

        // Adjacent points are connected with nothing needed
        for (int cell = 0; cell < kCells; ++cell) {
            if (point[cell] < 0) continue;
            forNeighbours(cell, [&](int n) {
                if (point[n] >= 0 && point[n] != point[cell]) addFull(point[cell], point[n], Cells{});
            });
            if (along(cell, colour) == 0) addFull(point[cell], first_, Cells{});
            if (along(cell, colour) == kSize - 1) addFull(point[cell], last_, Cells{});
        }
    }

    template <typename F>
    static void forNeighbours(int cell, F f) {
        const int x = cell / kSize, y = cell % kSize;
        for (int i = 0; i < 6; ++i) {
            const int nx = x + kDx[i], ny = y + kDy[i];
            if (nx >= 0 && nx < kSize && ny >= 0 && ny < kSize) f(nx * kSize + ny);
        }
    }

    // Whether `p` is an empty cell in `carrier` (a connection cannot rely on its own end)
    bool inside(int p, const Cells& carrier) const { return cellOf_[p] >= 0 && carrier.has(cellOf_[p]); }

    void addFull(int a, int b, const Cells& carrier) {
        if (a == b || inside(a, carrier) || inside(b, carrier) || added_ >= kMaxAdded) return;
        Pair& p = pair(a, b);
        int kept = 0;
        for (int i = 0; i < p.full; ++i) {
            if (p.fulls[i].within(carrier)) return;           // one at least as good is known
            if (!carrier.within(p.fulls[i])) p.fulls[kept++] = p.fulls[i];  // drop the worse ones
        }
        p.full = static_cast<std::uint8_t>(kept);
        if (p.full == kMaxFull) {
            int largest = 0;
            for (int i = 1; i < p.full; ++i) {
                if (p.fulls[i].count() > p.fulls[largest].count()) largest = i;
            }
            if (carrier.count() >= p.fulls[largest].count()) return;
            p.fulls[largest] = carrier;
        } else {
            p.fulls[p.full++] = carrier;
        }
        ++added_;
        partners_[a][b >> 6] |= 1ull << (b & 63);
        partners_[b][a >> 6] |= 1ull << (a & 63);
        queue_.push({a, b, carrier, carrier.count()});
    }

    void addSemi(int a, int b, const Cells& carrier) {
        if (a == b || inside(a, carrier) || inside(b, carrier) || added_ >= kMaxAdded) return;
        Pair& p = pair(a, b);
        for (int i = 0; i < p.full; ++i) {
            if (p.fulls[i].within(carrier)) return;  // already fully connected with less
        }
        for (int i = 0; i < p.semi; ++i) {
            if (p.semis[i].within(carrier)) return;
        }

        // OR rule, tried before the new connection might be dropped for lack of
        // room: add the known semi connection that shrinks the common cells
        // most, until none are left (then the pair is fully connected)
        Cells common = carrier;
        std::array<int, kMaxSemi> chosen;
        int chosenCount = 0;
        while (chosenCount < kMaxSemi) {
            int best = -1, bestCommon = common.count(), bestSize = 0;
            for (int i = 0; i < p.semi; ++i) {
                const int n = (common & p.semis[i]).count(), size = p.semis[i].count();
                if (n < bestCommon || (best >= 0 && n == bestCommon && size < bestSize)) {
                    best = i;
                    bestCommon = n;
                    bestSize = size;
                }
            }
            if (best < 0) break;
            chosen[chosenCount++] = best;
            common = common & p.semis[best];
            if (common.empty()) {
                // Drop any chosen connection the others do without, then join the rest
                for (int drop = chosenCount - 1; drop >= 0; --drop) {
                    Cells without = carrier;
                    for (int i = 0; i < chosenCount; ++i) {
                        if (i != drop) without = without & p.semis[chosen[i]];
                    }
                    if (without.empty()) chosen[drop] = chosen[--chosenCount];
                }
                Cells all = carrier;
                for (int i = 0; i < chosenCount; ++i) all = all | p.semis[chosen[i]];
                addFull(a, b, all);
                return;
            }
        }

        // Keep it, dropping the ones it makes redundant, or the largest if full
        int kept = 0;
        for (int i = 0; i < p.semi; ++i) {
            if (!carrier.within(p.semis[i])) p.semis[kept++] = p.semis[i];
        }
        p.semi = static_cast<std::uint8_t>(kept);
        if (p.semi == kMaxSemi) {
            int largest = 0;
            for (int i = 1; i < p.semi; ++i) {
                if (p.semis[i].count() > p.semis[largest].count()) largest = i;
            }
            if (carrier.count() >= p.semis[largest].count()) return;
            p.semis[largest] = carrier;
        } else {
            p.semis[p.semi++] = carrier;
        }
        ++added_;
    }

    // A new full connection a-b: join it to every full connection at a or b
    void andRule(int a, int b, const Cells& carrier) {
        for (int side = 0; side < 2; ++side) {
            const int z = side == 0 ? a : b, other = side == 0 ? b : a;
            if (z == first_ || z == last_) continue;  // a side joins nothing to anything
            for (int word = 0; word < 2; ++word) {
                std::uint64_t bits = partners_[z][word];
                while (bits) {
                    const int w = word * 64 + std::countr_zero(bits);
                    bits &= bits - 1;
                    if (w == other) continue;
                    const Pair& zw = pair(z, w);
                    for (int i = 0; i < zw.full; ++i) {
                        const Cells& d = zw.fulls[i];
                        if (d.meets(carrier) || inside(w, carrier) || inside(other, d)) continue;
                        if (isStone_[z]) {
                            addFull(other, w, carrier | d);
                        } else {
                            addSemi(other, w, carrier | d | Cells::of(cellOf_[z]));
                        }
                    }
                }
            }
        }
    }

    static std::bitset<kCells> toBitset(const Cells& cells) {
        std::bitset<kCells> result;
        for (int cell = 0; cell < kCells; ++cell) result[cell] = cells.has(cell);
        return result;
    }

    std::vector<Pair> pairs_ = std::vector<Pair>(kMaxPoints * kMaxPoints);
    std::uint32_t stamp_ = 0;
    std::priority_queue<Work> queue_;
    int added_ = 0;
    int count_ = 0, first_ = 0, last_ = 0;
    std::array<int, kMaxPoints> cellOf_;   // each point's cell if it is an empty cell, else -1
    std::array<bool, kMaxPoints> isStone_;
    std::array<std::array<std::uint64_t, 2>, kMaxPoints> partners_;  // points with a full connection
    Cells empty_;
};

}  // namespace

HSearchResult hSearch(const Board& board, Colour colour) {
    // About 3 MB of tables per thread, kept between calls
    thread_local HSearcher searcher;
    return searcher.run(board, colour);
}

}  // namespace hex
