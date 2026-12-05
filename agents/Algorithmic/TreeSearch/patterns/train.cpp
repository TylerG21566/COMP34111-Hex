// Learns move ratings from MoHex's games (made by mohex_games.py).
//
//   train <games.jsonl> <PatternWeights.cpp to write> [min shape12 count = 40] [rounds = 40]
//
// Build from agents/Algorithmic:
//   g++ -std=c++20 -O3 -I TreeSearch/bot/include -o /tmp/train TreeSearch/patterns/train.cpp \
//       $(find TreeSearch/bot/src -name '*.cpp')
//
// Each move MoHex chose is a win for its features over the features of every
// other move it could have played (the empty cells left after the inferior
// cells are filled in, as the search sees them). A move's strength is the
// product of one weight per feature (its shape, where the last move was, how
// far it is from the sides), and the chance of choosing a move is its share
// of the total strength: the Bradley-Terry model, fitted by
// minorization-maximization (Coulom, "Computing Elo Ratings of Move Patterns
// in the Game of Go", 2007). Every 10th game is kept back to measure how
// often the top-rated move is MoHex's move, against the hand-set ratings.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "evaluation/Patterns.h"
#include "evaluation/PlayoutEvaluator.h"
#include "game/Inferior.h"

using namespace hex;

namespace {

struct Candidate {
    std::uint32_t shape12;
    std::uint16_t shape6;
    std::uint8_t local, line;
    std::uint32_t shape = 0;  // feature id, set once the common shape12s are known
};

struct Position {
    int first, count, chosen;  // its candidates, and which one MoHex played
    std::array<float, kCells> handSet;
    std::vector<int> cells;
};

struct Game {
    int opening = 0;
    std::vector<int> moves;
};

std::vector<Game> readGames(const std::string& path) {
    std::vector<Game> games;
    std::ifstream in(path);
    for (std::string line; std::getline(in, line);) {
        Game game;
        const std::size_t open = line.find("\"opening\":");
        game.opening = std::stoi(line.substr(open + 10));
        const std::size_t start = line.find('[', line.find("\"moves\"")), end = line.find(']', start);
        std::stringstream list(line.substr(start + 1, end - start - 1));
        for (std::string item; std::getline(list, item, ',');) {
            const std::size_t a = item.find('"'), b = item.rfind('"');
            const std::string move = item.substr(a + 1, b - a - 1);  // e.g. "c10": column c, row 10
            game.moves.push_back((std::stoi(move.substr(1)) - 1) * kSize + (move[0] - 'a'));
        }
        games.push_back(game);
    }
    return games;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "usage: train <games.jsonl> <PatternWeights.cpp> [min shape12 count] [rounds]\n";
        return 1;
    }
    const int minCount = argc > 3 ? std::stoi(argv[3]) : 40;
    const int rounds = argc > 4 ? std::stoi(argv[4]) : 40;
    const std::vector<Game> games = readGames(argv[1]);
    const auto handSet = makeEvaluator("playout-handset");

    // Every position after the random opening, split into training and test
    std::vector<Candidate> candidates[2];
    std::vector<Position> positions[2];
    long skipped = 0;
    for (std::size_t g = 0; g < games.size(); ++g) {
        const int set = g % 10 == 9 ? 1 : 0;
        Board board;
        for (std::size_t m = 0; m < games[g].moves.size(); ++m) {
            const int move = games[g].moves[m];
            if (static_cast<int>(m) >= games[g].opening) {
                const InferiorResult inferior = inferiorCells(board);
                if (!inferior.moves[move]) {
                    ++skipped;  // MoHex played a cell the search never would
                } else {
                    Position p{static_cast<int>(candidates[set].size()), 0, -1, {}, {}};
                    if (set == 1) p.handSet = handSet->evaluate(inferior.filled).policy;
                    for (int cell = 0; cell < kCells; ++cell) {
                        if (!inferior.moves[cell]) continue;
                        if (cell == move) p.chosen = p.count;
                        const MoveFeatures f = moveFeatures(inferior.filled, cell);
                        candidates[set].push_back({f.shape12, f.shape6, f.local, f.line});
                        if (set == 1) p.cells.push_back(cell);
                        ++p.count;
                    }
                    positions[set].push_back(std::move(p));
                }
            }
            if (board.play(move)) break;
        }
    }

    // Shape ids: each shape12 seen often enough, then the shape6s for the rest
    std::unordered_map<std::uint32_t, int> seen;
    for (const Candidate& c : candidates[0]) ++seen[c.shape12];
    std::vector<std::uint32_t> common;
    for (const auto& [shape, n] : seen) {
        if (n >= minCount) common.push_back(shape);
    }
    std::sort(common.begin(), common.end());
    std::unordered_map<std::uint32_t, int> id;
    for (std::size_t i = 0; i < common.size(); ++i) id[common[i]] = static_cast<int>(i);
    const int shapes = static_cast<int>(common.size()) + kShape6Values;
    for (auto& list : candidates) {
        for (Candidate& c : list) {
            const auto it = id.find(c.shape12);
            c.shape = it != id.end() ? it->second : static_cast<int>(common.size()) + c.shape6;
        }
    }
    std::cout << games.size() << " games, " << positions[0].size() << " training and " << positions[1].size()
              << " test positions (" << skipped << " skipped), " << candidates[0].size() << " candidates, "
              << common.size() << " common shape12s\n";

    // Fit, one group of weights at a time
    std::vector<double> shape(shapes, 1.0), local(kLocalValues, 1.0), line(kLineValues, 1.0);
    auto strength = [&](const Candidate& c) { return shape[c.shape] * local[c.local] * line[c.line]; };
    for (int round = 0; round < rounds; ++round) {
        for (int group = 0; group < 3; ++group) {
            std::vector<double>& gamma = group == 0 ? shape : group == 1 ? local : line;
            auto of = [&](const Candidate& c) -> int { return group == 0 ? c.shape : group == 1 ? c.local : c.line; };
            std::vector<double> wins(gamma.size(), 0.0), denominator(gamma.size(), 0.0);
            for (const Position& p : positions[0]) {
                double total = 0;
                for (int i = 0; i < p.count; ++i) total += strength(candidates[0][p.first + i]);
                for (int i = 0; i < p.count; ++i) {
                    const Candidate& c = candidates[0][p.first + i];
                    denominator[of(c)] += strength(c) / gamma[of(c)] / total;
                }
                wins[of(candidates[0][p.first + p.chosen])] += 1;
            }
            // A virtual win and loss against a weight of 1 keeps rare features near 1
            for (std::size_t i = 0; i < gamma.size(); ++i) {
                gamma[i] = (wins[i] + 1) / (denominator[i] + 2 / (gamma[i] + 1));
            }
        }

        if (round % 10 == 9 || round == rounds - 1) {
            // How often the top-rated move is MoHex's, and the mean log chance of MoHex's move
            for (int set = 0; set < 2; ++set) {
                long top = 0, handTop = 0;
                double logChance = 0;
                for (const Position& p : positions[set]) {
                    double total = 0, best = -1, chosen = 0;
                    int bestIndex = 0;
                    for (int i = 0; i < p.count; ++i) {
                        const double s = strength(candidates[set][p.first + i]);
                        total += s;
                        if (s > best) best = s, bestIndex = i;
                        if (i == p.chosen) chosen = s;
                    }
                    top += bestIndex == p.chosen;
                    logChance += std::log(chosen / total);
                    if (set == 1) {
                        int handBest = 0;
                        for (int i = 1; i < p.count; ++i) {
                            if (p.handSet[p.cells[i]] > p.handSet[p.cells[handBest]]) handBest = i;
                        }
                        handTop += handBest == p.chosen;
                    }
                }
                const double n = static_cast<double>(positions[set].size());
                std::cout << "round " << round + 1 << (set ? " test" : " training") << ": top move "
                          << 100.0 * top / n << "%, mean log chance " << logChance / n;
                if (set == 1) std::cout << " (hand-set ratings: top move " << 100.0 * handTop / n << "%)";
                std::cout << "\n";
            }
        }
    }

    // Write the weights as C++
    std::ofstream out(argv[2]);
    out << "// Generated by patterns/train.cpp from " << games.size() << " MoHex games: do not edit.\n"
        << "#include \"evaluation/Patterns.h\"\n\nnamespace hex::learned {\n"
        << "extern const bool kTrained = true;\n"
        << "extern const int kShape12Count = " << common.size() << ";\n"
        << "extern const std::uint32_t kShape12Keys[] = {";
    for (std::size_t i = 0; i < common.size(); ++i) out << (i % 8 ? " " : "\n    ") << common[i] << ",";
    out << "\n};\nextern const float kShape12Gammas[] = {";
    for (std::size_t i = 0; i < common.size(); ++i) out << (i % 8 ? " " : "\n    ") << static_cast<float>(shape[i]) << ",";
    out << "\n};\nextern const float kShape6Gammas[kShape6Values] = {";
    for (int i = 0; i < kShape6Values; ++i) {
        out << (i % 8 ? " " : "\n    ") << static_cast<float>(shape[common.size() + i]) << ",";
    }
    out << "\n};\nextern const float kLocalGammas[kLocalValues] = {";
    for (double g : local) out << static_cast<float>(g) << ", ";
    out << "};\nextern const float kLineGammas[kLineValues] = {";
    for (int i = 0; i < kLineValues; ++i) out << (i % 5 ? " " : "\n    ") << static_cast<float>(line[i]) << ",";
    out << "\n};\n}  // namespace hex::learned\n";
    std::cout << "wrote " << argv[2] << "\n";
}
