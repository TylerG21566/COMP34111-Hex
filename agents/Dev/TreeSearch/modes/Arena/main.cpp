// arena <evaluator A> <evaluator B> [games] [simulations] [parallel] [seed]
// Plays A against B and prints A's score. Evaluators are named as in
// makeEvaluator, e.g. playout, playout-norave or uniform. Games come in pairs:
// the same random 2-move opening, once with each as Red, so neither gets an
// easier start. The last line is "score <A's wins> <games>".

#include <atomic>
#include <chrono>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "evaluation/PlayoutEvaluator.h"  // makeEvaluator
#include "mcts/Search.h"

using namespace hex;

// Whether `red` wins from `board` (after the opening) against `blue`
bool redWins(Board board, const Evaluator& red, const Evaluator& blue, int simulations) {
    SearchConfig config;
    config.simulations = simulations;
    config.timeLimit = std::chrono::hours(1);
    config.threads = 1;
    Search searches[] = {Search(red, config), Search(blue, config)};
    for (;;) {
        const bool redMoves = board.toMove() == Colour::Red;
        if (board.play(searches[redMoves ? 0 : 1].run(board).bestCell)) return redMoves;
    }
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "usage: arena <evaluator A> <evaluator B> [games] [simulations] [parallel] [seed]\n";
        return 1;
    }
    const int games = argc > 3 ? std::stoi(argv[3]) : 100;
    const int simulations = argc > 4 ? std::stoi(argv[4]) : 200;
    const int parallel = argc > 5 ? std::stoi(argv[5]) : 8;
    const unsigned seed = argc > 6 ? std::stoul(argv[6]) : 1;
    const auto a = makeEvaluator(argv[1]), b = makeEvaluator(argv[2]);

    std::atomic<int> next{0}, aWins{0}, played{0};
    auto worker = [&] {
        for (int game; (game = next++) < games;) {
            std::mt19937 rng(seed * 1000003u + game / 2);  // both games of a pair: same opening
            Board board;
            for (int move = 0; move < 2;) {
                const int cell = static_cast<int>(rng() % kCells);
                if (board.isEmpty(cell)) board.play(cell), ++move;
            }
            const bool aIsRed = game % 2 == 0;
            const bool red = aIsRed ? redWins(board, *a, *b, simulations)
                                    : redWins(board, *b, *a, simulations);
            aWins += red == aIsRed;
            std::cerr << "game " << ++played << "/" << games << ": A " << aWins << "\n";
        }
    };
    std::vector<std::thread> threads;
    for (int i = 0; i < parallel; ++i) threads.emplace_back(worker);
    for (auto& t : threads) t.join();
    std::cout << "score " << aWins << " " << games << "\n";
}
