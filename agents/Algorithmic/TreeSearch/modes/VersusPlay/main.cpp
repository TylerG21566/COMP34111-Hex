// The program AlgorithmicAgent.py starts: cpp_agent <R|B> <board size> [evaluator]
// The evaluator is "playout" (the default) or another name makeEvaluator knows.
// The colour is not used: the board in each message gives the side to move,
// which stays correct when either player swaps.

#include <exception>
#include <iostream>
#include <memory>
#include <string>

#include "evaluation/PlayoutEvaluator.h"
#include "mcts/Search.h"
#include "protocol/Protocol.h"

namespace {

constexpr int cellAt(int x, int y) { return x * hex::kSize + y; }

// With the swap rule, the first move should be as strong as possible while
// still not worth swapping. Which first moves are worth swapping comes from
// Benzene's table (share/swap-moves.txt, by Ryan Hayward; its "a9" is our
// row 8, column 0). On 11x11 it swaps every first move except these: Red's
// own edge rows (but not the acute corners), f2, k3 and a9.
bool notWorthSwapping(int cell) {
    const int x = cell / hex::kSize, y = cell % hex::kSize;
    if (x == 0) return y <= 9;    // row 1: a1 to j1 (k1, the acute corner, is swapped)
    if (x == 10) return y >= 1;   // row 11: b11 to k11 (a11 is swapped)
    return cell == cellAt(1, 5) || cell == cellAt(2, 10) || cell == cellAt(8, 0);  // f2, k3, a9
}

// Red's first move: a9, the strongest of the moves not worth swapping (MoHex
// rates it 0.51 for Blue). k3 is the same move turned 180 degrees.
constexpr int kOpeningCell = cellAt(8, 0);

bool shouldSwapForOpening(const hex::Board& board) {
    int openingMove = -1;
    for (int cell = 0; cell < hex::kCells; ++cell) {
        if (board.isEmpty(cell)) continue;
        if (openingMove >= 0) return false;
        openingMove = cell;
    }
    return openingMove >= 0 && !notWorthSwapping(openingMove);
}

std::string chooseReply(hex::Search& search, const hex::Request& request) {
    if (request.turn == 1) return hex::formatMove(kOpeningCell);
    if (request.turn == 2 && shouldSwapForOpening(request.board)) {
        return hex::formatSwap();
    }

    const hex::SearchResult result = search.run(request.board);
    std::cerr << "turn " << request.turn << ": value " << result.value << ", "
              << result.simulations << " simulations\n";

    return hex::formatMove(result.bestCell);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 3 && argc != 4) {
        std::cerr << "usage: cpp_agent <R|B> <board size> [evaluator]\n";
        return 1;
    }
    if (std::string(argv[2]) != std::to_string(hex::kSize)) {
        std::cerr << "only " << hex::kSize << "x" << hex::kSize << " boards are supported\n";
        return 1;
    }

    hex::SearchConfig config;
    std::unique_ptr<hex::Evaluator> evaluator;
    try {
        evaluator = hex::makeEvaluator(argc == 4 ? argv[3] : "playout");
    } catch (const std::exception& e) {
        std::cerr << "cpp_agent: " << e.what() << "\n";
        return 1;
    }
    config.simulations = 100'000'000;  // playouts are cheap: only the time limit stops the search
    hex::Search search(*evaluator, config);

    std::string line;
    while (std::getline(std::cin, line)) {
        try {
            std::cout << chooseReply(search, hex::parseRequest(line)) << std::endl;
        } catch (const std::exception& e) {
            std::cerr << "cpp_agent: " << e.what() << " in: " << line << "\n";
            return 1;
        }
    }
    return 0;
}
