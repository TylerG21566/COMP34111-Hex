// selfplay <weights | uniform> <out.bin> [games] [simulations] [parallel] [seed]
// Writes one fixed-size record per position (see section 4 of docs/Team/Training/Self-Play-Details.md).

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "evaluation/AotiEvaluator.h"     // loadEvaluator
#include "evaluation/UniformEvaluator.h"
#include "mcts/Search.h"

namespace {

using namespace hex;

struct Settings {
    std::string network;
    std::string output;
    int games = 100;
    int simulations = 200;
    int parallel = 8;
    int sampledMoves = 12;   // moves chosen in proportion to visits; then the best
    std::uint64_t seed = 1;
};

// One training example, in the board's own frame: Python does the encoding
// and mirroring, so changing them never means generating the games again.
struct Position {
    std::array<std::uint8_t, kCells> cells{};  // 0 empty, 1 Red, 2 Blue (as Colour)
    std::uint8_t toMove = 0;                   // 1 Red, 2 Blue
    std::int8_t result = 0;                    // +1 / -1 for toMove
    std::uint8_t full = 1;                     // full-size search (for varying the search size later)
    std::array<float, kCells> policy{};        // visit distribution, sums to 1
};

std::array<float, kCells> policyTarget(const SearchResult& result) {
    std::array<float, kCells> target{};
    const int total = std::accumulate(result.visits.begin(), result.visits.end(), 0);
    if (result.proven || total == 0) {
        target[result.bestCell] = 1.0f;     // a certain move: teach exactly that
        return target;
    }
    for (int cell = 0; cell < kCells; ++cell) {
        target[cell] = static_cast<float>(result.visits[cell]) / total;
    }
    return target;
}

int chooseMove(const SearchResult& result, int moveNumber, const Settings& settings,
               std::mt19937_64& rng) {
    // Any first move, so the value head learns every opening: the swap
    // decision and Red's choice of opening both depend on it
    if (moveNumber == 0) return std::uniform_int_distribution<int>(0, kCells - 1)(rng);
    if (result.proven || moveNumber >= settings.sampledMoves) return result.bestCell;
    const int total = std::accumulate(result.visits.begin(), result.visits.end(), 0);
    if (total == 0) return result.bestCell;
    // In proportion to visits (temperature 1): varied openings, still sensible
    std::discrete_distribution<int> pick(result.visits.begin(), result.visits.end());
    return pick(rng);
}

std::vector<Position> playGame(const Evaluator& evaluator, const Settings& settings,
                               std::uint64_t gameSeed) {
    SearchConfig config;
    config.simulations = settings.simulations;
    config.timeLimit = std::chrono::hours(1);   // the simulation count is the only limit
    config.threads = 1;
    config.noiseFraction = 0.25f;
    config.seed = gameSeed;
    Search search(evaluator, config);           // one per game, so its noise RNG keeps running
    std::mt19937_64 rng(gameSeed * 0x9E3779B97F4A7C15ull + 1);

    Board board;                                // empty, Red to move; no swap in self-play
    std::vector<Position> positions;
    for (int move = 0;; ++move) {
        const SearchResult result = search.run(board);

        Position& position = positions.emplace_back();
        for (int cell = 0; cell < kCells; ++cell) {
            position.cells[cell] = static_cast<std::uint8_t>(board.at(cell));
        }
        position.toMove = static_cast<std::uint8_t>(board.toMove());
        position.policy = policyTarget(result);

        const auto mover = static_cast<std::uint8_t>(board.toMove());
        if (board.play(chooseMove(result, move, settings, rng))) {
            // Hex has no draws: the player who just moved won
            for (Position& p : positions) p.result = p.toMove == mover ? 1 : -1;
            return positions;
        }
    }
}

void write(std::ofstream& out, const std::vector<Position>& positions) {
    // Field by field, so struct padding can't creep in.
    // Little-endian: Network.cpp already static_asserts this.
    for (const Position& p : positions) {
        out.write(reinterpret_cast<const char*>(p.cells.data()), kCells);
        out.put(static_cast<char>(p.toMove));
        out.put(static_cast<char>(p.result));
        out.put(static_cast<char>(p.full));
        out.write(reinterpret_cast<const char*>(p.policy.data()), kCells * sizeof(float));
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "usage: selfplay <weights|uniform> <out.bin> [games] [simulations] "
                     "[parallel] [seed]\n";
        return 1;
    }
    Settings settings;
    settings.network = argv[1];
    settings.output = argv[2];
    if (argc > 3) settings.games = std::stoi(argv[3]);
    if (argc > 4) settings.simulations = std::stoi(argv[4]);
    if (argc > 5) settings.parallel = std::stoi(argv[5]);
    if (argc > 6) settings.seed = std::stoull(argv[6]);

    std::unique_ptr<Evaluator> evaluator;
    try {
        if (settings.network == "uniform") {
            evaluator = std::make_unique<UniformEvaluator>();
        } else {
            evaluator = loadEvaluator(settings.network, settings.parallel);
        }
    } catch (const std::exception& e) {
        std::cerr << "selfplay: " << e.what() << "\n";
        return 1;
    }

    std::ofstream out(settings.output, std::ios::binary | std::ios::app);
    if (!out) {
        std::cerr << "selfplay: cannot write " << settings.output << "\n";
        return 1;
    }

    std::atomic<int> nextGame{0};
    std::mutex outputLock;
    int finished = 0, redWins = 0;
    long long positionsWritten = 0;
    const auto start = std::chrono::steady_clock::now();

    auto worker = [&] {
        for (int game; (game = nextGame++) < settings.games;) {
            const std::vector<Position> positions =
                playGame(*evaluator, settings, settings.seed * 1000003ull + game);
            std::lock_guard<std::mutex> guard(outputLock);
            write(out, positions);               // a whole game at once
            out.flush();
            ++finished;
            positionsWritten += static_cast<long long>(positions.size());
            redWins += positions.front().result == 1;   // the first position is Red to move
            std::cerr << "game " << finished << "/" << settings.games << ": "
                      << positions.size() << " moves\n";
        }
    };
    std::vector<std::thread> threads;
    for (int i = 0; i < settings.parallel; ++i) threads.emplace_back(worker);
    for (std::thread& t : threads) t.join();

    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::cerr << finished << " games, " << positionsWritten << " positions, Red won "
              << redWins << ", " << (finished * 3600.0 / seconds) << " games/hour\n";
    return 0;
}