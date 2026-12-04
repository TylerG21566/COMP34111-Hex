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
#include "game/Opening.h"
#include "mcts/Search.h"
#include "mcts/TimeManager.h"
#include "protocol/Protocol.h"

namespace {

std::string chooseReply(hex::Search& search, hex::TimeManager& timeManager,
                        const hex::Request& request) {
    if (request.turn == 1) {
        timeManager.reset();
        return hex::formatMove(hex::kOpeningCell);
    }
    if (request.turn == 2 && hex::shouldSwapOpening(request.board)) {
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
    evaluator->evaluate(hex::Board());  // warm static tables before turn 1
    hex::Search search(*evaluator, config);
    hex::TimeManager timeManager;

    std::string line;
    while (std::getline(std::cin, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line == "READY") {
            std::cout << "READY" << std::endl;
            continue;
        }
        try {
            std::cout << chooseReply(search, timeManager, hex::parseRequest(line)) << std::endl;
        } catch (const std::exception& e) {
            std::cerr << "cpp_agent: " << e.what() << " in: " << line << "\n";
            return 1;
        }
    }
    return 0;
}
