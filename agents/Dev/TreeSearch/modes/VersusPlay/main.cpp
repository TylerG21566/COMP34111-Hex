// The program DevAgent.py starts: cpp_agent <R|B> <board size> [evaluator]
// The evaluator is "playout" (the default) or another name makeEvaluator knows.
// The colour is not used: the board in each message gives the side to move,
// which stays correct when either player swaps.

#include <chrono>
#include <exception>
#include <iostream>
#include <memory>
#include <string>

#include "evaluation/PlayoutEvaluator.h"
#include "mcts/Search.h"
#include "mcts/TimeManager.h"
#include "protocol/Protocol.h"

namespace {

// Red's first move. A fixed move off the centre, so that it is not an obvious
// swap.
// If Blue (2nd move), use distance from center as heuristic for determing if swap or not
// Should swap if distance is <= distance between C2 and center
constexpr int kOpeningCell = 1 * hex::kSize + 2;

constexpr int absolute(int value) { return value < 0 ? -value : value; }

constexpr int hexDistance(int first, int second) {
    const int dx = first / hex::kSize - second / hex::kSize;
    const int dy = first % hex::kSize - second % hex::kSize;
    const int dz = dx + dy;
    const int ax = absolute(dx), ay = absolute(dy), az = absolute(dz);
    return ax > ay ? (ax > az ? ax : az) : (ay > az ? ay : az);
}

bool shouldSwapForOpening(const hex::Board& board) {
    int openingMove = -1;
    for (int cell = 0; cell < hex::kCells; ++cell) {
        if (board.isEmpty(cell)) continue;
        if (openingMove >= 0) return false;
        openingMove = cell;
    }
    if (openingMove < 0) return false;

    constexpr int center = (hex::kSize / 2) * hex::kSize + hex::kSize / 2;
    return hexDistance(openingMove, center) <= hexDistance(kOpeningCell, center);
}

std::string chooseReply(hex::Search& search, hex::TimeManager& timeManager,
                        const hex::Request& request) {
    if (request.turn == 1) {
        timeManager.reset();
        return hex::formatMove(kOpeningCell);
    }
    if (request.turn == 2 && shouldSwapForOpening(request.board)) {
        timeManager.reset();
        return hex::formatSwap();
    }

    const hex::MoveBudget budget = timeManager.allocate(request.turn);
    search.setTimeLimits(budget.timeLimit, budget.maxTimeLimit);
    const auto start = std::chrono::steady_clock::now();
    const hex::SearchResult result = search.run(request.board);
    const auto elapsed =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start);
    timeManager.record(elapsed);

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
    config.earlyStop = true;
    hex::Search search(*evaluator, config);
    hex::TimeManager timeManager;

    std::string line;
    while (std::getline(std::cin, line)) {
        try {
            std::cout << chooseReply(search, timeManager, hex::parseRequest(line)) << std::endl;
        } catch (const std::exception& e) {
            std::cerr << "cpp_agent: " << e.what() << " in: " << line << "\n";
            return 1;
        }
    }
    return 0;
}
