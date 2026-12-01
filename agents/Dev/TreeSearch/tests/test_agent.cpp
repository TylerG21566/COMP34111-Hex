// Run from agents/Dev:
//   g++ -std=c++20 -O2 -Wall -Wextra -pthread -I TreeSearch/bot/include -o /tmp/test_agent TreeSearch/tests/test_agent.cpp TreeSearch/bot/src/*/*.cpp && /tmp/test_agent

#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "evaluation/NetworkEvaluator.h"
#include "mcts/Search.h"
#include "protocol/Protocol.h"

using namespace hex;

static int failures = 0;

static void check(bool condition, const std::string& name) {
    std::cout << (condition ? "ok    " : "FAIL  ") << name << "\n";
    if (!condition) ++failures;
}

static int cell(int x, int y) { return x * kSize + y; }

// Red on column 5 except row 10; Blue on 10 cells that connect nothing.
static std::string nearlyWonByRed(bool blueHasExtraStone) {
    std::string text;
    for (int x = 0; x < kSize; ++x) {
        std::string row(kSize, '0');
        if (x < kSize - 1) {
            row[5] = 'R';
            if (x % 2 == 0) row[0] = 'B';
            if (x % 2 == 0 && x > 0) row[10] = 'B';
        }
        if (x == 10 && blueHasExtraStone) row[0] = 'B';
        text += (x ? "," : "") + row;
    }
    return text;
}

static Linear randomLinear(int inputs, int outputs, std::mt19937& rng) {
    const float range = std::sqrt(6.0f / static_cast<float>(inputs + outputs));
    std::uniform_real_distribution<float> weight(-range, range);
    Linear linear{inputs, outputs, {}, std::vector<float>(outputs, 0.0f)};
    for (int i = 0; i < inputs * outputs; ++i) linear.weights.push_back(weight(rng));
    return linear;
}

static Conv2d randomConv(int in, int out, int kernel, std::mt19937& rng) {
    const float range = std::sqrt(6.0f / static_cast<float>((in + out) * kernel * kernel));
    std::uniform_real_distribution<float> weight(-range, range);
    Conv2d conv{in, out, kernel, {}, std::vector<float>(out, 0.1f)};
    for (int i = 0; i < out * in * kernel * kernel; ++i) conv.weights.push_back(weight(rng));
    return conv;
}

// A small AlphaZero-style network: a convolution, one residual block, and heads
static Network randomConvNetwork(int seed) {
    std::mt19937 rng(seed);
    constexpr int kChannels = 8;
    Layers trunk{randomConv(Network::kPlanes, kChannels, 3, rng), Relu{},
                 Residual{{randomConv(kChannels, kChannels, 3, rng), Relu{},
                           randomConv(kChannels, kChannels, 3, rng)}},
                 Relu{}};
    Layers valueHead{randomConv(kChannels, 1, 1, rng), Relu{}, randomLinear(kCells, 16, rng),
                     Relu{}, randomLinear(16, 1, rng), Tanh{}};
    Layers policyHead{randomConv(kChannels, 1, 1, rng)};
    return Network(trunk, valueHead, policyHead);
}

static Network randomNetwork(int seed) {
    std::mt19937 rng(seed);
    Layers trunk{randomLinear(Network::kInputs, 64, rng), Relu{}};
    Layers valueHead{randomLinear(64, 1, rng), Tanh{}};
    Layers policyHead{randomLinear(64, kCells, rng)};
    return Network(trunk, valueHead, policyHead);
}

static void testNetworkShapes() {
    std::mt19937 rng(1);
    auto refused = [](Layers trunk, Layers valueHead, Layers policyHead) {
        try {
            Network(trunk, valueHead, policyHead);
        } catch (const std::invalid_argument&) {
            return true;
        }
        return false;
    };
    const Layers trunk{randomLinear(Network::kInputs, 32, rng), Relu{}};
    const Layers value{randomLinear(32, 1, rng), Tanh{}};
    const Layers policy{randomLinear(32, kCells, rng)};
    check(!refused(trunk, value, policy), "network: a valid shape is accepted");
    check(!refused({}, {randomLinear(Network::kInputs, 1, rng), Tanh{}},
                   {randomLinear(Network::kInputs, kCells, rng)}),
          "network: no hidden layers is accepted");
    check(refused({randomLinear(100, 32, rng)}, value, policy), "network: wrong inputs are refused");
    check(refused(trunk, {randomLinear(32, 2, rng), Tanh{}}, policy),
          "network: wrong value outputs are refused");
    check(refused(trunk, {randomLinear(32, 1, rng)}, policy),
          "network: a value head without tanh is refused");
    check(refused(trunk, value, {randomLinear(32, 100, rng)}),
          "network: wrong policy outputs are refused");
    check(refused({randomLinear(Network::kInputs, 40, rng)}, value, policy),
          "network: layers that do not fit together are refused");

    bool built = true;
    try { randomConvNetwork(1); } catch (const std::invalid_argument&) { built = false; }
    check(built, "network: a convolutional network is accepted");
    const Layers convValue{randomLinear(4 * kCells, 1, rng), Tanh{}};
    const Layers convPolicy{randomConv(4, 1, 1, rng)};
    check(!refused({randomConv(Network::kPlanes, 4, 3, rng)}, convValue, convPolicy),
          "network: a convolution then a linear layer is accepted");
    check(refused({randomConv(2, 4, 3, rng)}, convValue, convPolicy),
          "network: a convolution with the wrong input channels is refused");
    check(refused({randomConv(Network::kPlanes, 4, 3, rng),
                   Residual{{randomConv(4, 5, 3, rng)}}},
                  convValue, convPolicy),
          "network: a residual block that changes the size is refused");
}

// A convolution that moves plane 0 one row down (weight 1) and one column right
// (weight 2), then a residual block that adds 2 * x + 0.5. Checked by hand.
static void testConvolution() {
    Conv2d shift{Network::kPlanes, 1, 3, std::vector<float>(Network::kPlanes * 9, 0.0f), {0.0f}};
    // weights are [kernel row][kernel column][in][out]; these use input plane 0
    shift.weights[(0 * 3 + 1) * Network::kPlanes] = 1.0f;  // row 0, column 1: reads (row - 1, column)
    shift.weights[(1 * 3 + 0) * Network::kPlanes] = 2.0f;  // row 1, column 0: reads (row, column - 1)
    const Conv2d scale{1, 1, 1, {2.0f}, {0.5f}};
    const Linear sum{kCells, 1, std::vector<float>(kCells, 0.01f), {0.0f}};
    const Network network({shift, Residual{{scale}}}, {sum, Tanh{}}, {});

    std::vector<float> input(Network::kInputs, 0.0f);
    for (auto [x, y] : {std::pair{4, 6}, std::pair{10, 3}, std::pair{2, 10}}) input[cell(x, y)] = 1.0f;
    std::vector<float> logits(kCells, 0.0f);
    logits[cell(5, 6)] = 1.0f;   // (4, 6) moved down
    logits[cell(4, 7)] = 2.0f;   // (4, 6) moved right
    logits[cell(10, 4)] = 2.0f;  // (10, 3) moved right; moved down it leaves the board
    logits[cell(3, 10)] = 1.0f;  // (2, 10) moved down; moved right it leaves the board

    // The residual block makes each logit 3 * l + 0.5; softmax ignores the 0.5
    float total = 0.0f, logitSum = 0.0f;
    for (float l : logits) total += std::exp(3.0f * l), logitSum += l;
    const Network::Output output = network.forward(input);
    bool policyOk = true;
    for (int c = 0; c < kCells; ++c) {
        policyOk &= std::fabs(output.policy[c] - std::exp(3.0f * logits[c]) / total) < 1e-6f;
    }
    const float value = std::tanh(0.01f * (3.0f * logitSum + 0.5f * kCells));
    check(policyOk, "convolution: moves values the right way and pads the edges with 0");
    check(std::fabs(output.value - value) < 1e-6f, "convolution: residual block adds its input");
}

static void writeFile(const std::string& path, const std::string& bytes) {
    std::ofstream(path, std::ios::binary) << bytes;
}

static void testNetworkFiles() {
    const std::string path =
        (std::filesystem::temp_directory_path() / "hex_test_network.bin").string();
    auto refused = [&](const std::string& bytes) {
        writeFile(path, bytes);
        try {
            Network::load(path);
        } catch (const std::runtime_error&) {
            return true;
        }
        return false;
    };
    const std::string version("\2\0\0\0", 4), one("\1\0\0\0", 4), zero(4, '\0');
    check(refused(""), "network file: empty is refused");
    check(refused("not a network file"), "network file: other files are refused");
    check(refused("HEXN" + version), "network file: cut short is refused");
    check(refused("HEXN" + one + zero + zero + zero),
          "network file: version 1 (two input planes) is refused");
    check(refused("HEXN" + version + one + std::string("\x63\0\0\0", 4)),
          "network file: an unknown layer is refused");
    check(refused("HEXN" + version + one + one + std::string(8, '\xff')),
          "network file: a huge layer is refused");
    check(refused("HEXN" + version + one + std::string("\4\0\0\0", 4) + std::string(12, '\xff')),
          "network file: a huge convolution is refused");
    check(refused("HEXN" + version + one + std::string("\4\0\0\0", 4) + one + one +
                  std::string("\2\0\0\0", 4)),
          "network file: an even kernel is refused");
    std::string nested = "HEXN" + version;
    for (int i = 0; i < 40; ++i) nested += one + std::string("\5\0\0\0", 4);
    check(refused(nested), "network file: deeply nested residual blocks are refused");
    std::filesystem::remove(path);
    bool threw = false;
    try { Network::load(path); } catch (const std::runtime_error&) { threw = true; }
    check(threw, "network file: a missing file is refused");
}

static void testNetwork() {
    // The same position for each colour: stones mirrored and colours swapped.
    // Blue moves in the first (3 Red, 2 Blue), Red in the second.
    std::string blueText, redText;
    for (int x = 0; x < kSize; ++x) {
        blueText += (x ? "," : "") + std::string(kSize, '0');
        redText += (x ? "," : "") + std::string(kSize, '0');
    }
    auto put = [](std::string& text, int x, int y, char c) { text[x * (kSize + 1) + y] = c; };
    const int redStones[][2] = {{1, 2}, {5, 6}, {9, 3}};
    const int blueStones[][2] = {{4, 4}, {7, 10}};
    for (auto& [x, y] : redStones) put(blueText, x, y, 'R'), put(redText, y, x, 'B');
    for (auto& [x, y] : blueStones) put(blueText, x, y, 'B'), put(redText, y, x, 'R');
    const Board blue = Board::fromProtocol(blueText), red = Board::fromProtocol(redText);
    check(blue.toMove() == Colour::Blue && red.toMove() == Colour::Red, "network: test positions");

    for (const bool conv : {false, true}) {
    const std::string kind = conv ? "convolutional network: " : "network: ";
    auto make = [conv](int seed) { return conv ? randomConvNetwork(seed) : randomNetwork(seed); };
    bool inRange = true, repeats = true, symmetric = true, differs = false;
    for (int seed = 0; seed < 20; ++seed) {
        NetworkEvaluator evaluator(make(seed));
        NetworkEvaluator same(make(seed));
        NetworkEvaluator other(make(seed + 100));
        const Evaluation a = evaluator.evaluate(blue), b = evaluator.evaluate(red);

        float total = 0.0f;
        for (float p : a.policy) {
            inRange &= std::isfinite(p) && p >= 0.0f;
            total += p;
        }
        inRange &= std::fabs(total - 1.0f) < 1e-4f && std::fabs(a.value) <= 1.0f;

        const Evaluation again = same.evaluate(blue);
        repeats &= again.value == a.value && again.policy == a.policy;
        differs |= other.evaluate(blue).value != a.value;

        symmetric &= a.value == b.value;
        for (int x = 0; x < kSize; ++x) {
            for (int y = 0; y < kSize; ++y) symmetric &= a.policy[cell(x, y)] == b.policy[cell(y, x)];
        }
    }
    check(inRange, kind + "value in [-1, 1], policy sums to 1");
    check(repeats, kind + "same seed gives the same output");
    check(differs, kind + "other weights give another output");
    check(symmetric, kind + "both colours are treated the same");
    }
}

// The search must find forced results even when the evaluator knows nothing.
static void testSearch() {
    bool findsWin = true, findsBlock = true, provesWin = true, seesLoss = true;
    for (int seed = 0; seed < 20; ++seed) {
        NetworkEvaluator evaluator(randomNetwork(seed));
        Search search(evaluator, SearchConfig{});

        // Red wins at (10,4) or (10,5), the two cells below (9,5)
        Board red = Board::fromProtocol(nearlyWonByRed(true));
        if (red.toMove() != Colour::Red) { findsWin = false; break; }
        const int chosen = search.run(red).bestCell;
        findsWin &= chosen == cell(10, 4) || chosen == cell(10, 5);

        // With (10,4) filled by Blue, Blue must block at (10,5)
        std::string text = nearlyWonByRed(false);
        text[10 * (kSize + 1) + 4] = 'B';
        text[8 * (kSize + 1) + 0] = '0';
        Board blue = Board::fromProtocol(text);
        if (blue.toMove() != Colour::Blue) { findsBlock = false; break; }
        findsBlock &= search.run(blue).bestCell == cell(10, 5);

        // Without (9,5), that cell threatens both (10,4) and (10,5). An untrained
        // evaluator can mislead the search for a while, so it gets more time.
        std::string fork = nearlyWonByRed(true);
        fork[9 * (kSize + 1) + 5] = '0';
        fork[10 * (kSize + 1) + 0] = '0';
        Board forkBoard = Board::fromProtocol(fork);
        if (forkBoard.toMove() != Colour::Red) { provesWin = false; break; }
        SearchConfig longConfig;
        longConfig.simulations = 100000;
        longConfig.timeLimit = std::chrono::seconds(20);
        Search longSearch(evaluator, longConfig);
        provesWin &= longSearch.run(forkBoard).value == 1.0f;

        // Blue cannot stop both (10,4) and (10,5), but must still play legally.
        // The search stops at the last unproven move, so its value is not checked.
        Board lost = Board::fromProtocol(nearlyWonByRed(false));
        if (lost.toMove() != Colour::Blue) { seesLoss = false; break; }
        const SearchResult result = search.run(lost);
        seesLoss &= result.bestCell >= 0 && lost.isEmpty(result.bestCell);
    }
    check(findsWin, "search plays a win in one (20 seeds)");
    check(findsBlock, "search blocks a loss in one (20 seeds)");
    check(provesWin, "search proves a double threat wins (20 seeds)");
    check(seesLoss, "search plays a legal move when every move loses (20 seeds)");
}

// One thread and several threads search the same way, and stop at the limit.
static void testThreads() {
    std::string text;
    for (int x = 0; x < kSize; ++x) text += (x ? "," : "") + std::string(kSize, '0');
    text[1 * (kSize + 1) + 2] = 'R';
    const Board board = Board::fromProtocol(text);
    NetworkEvaluator evaluator(randomNetwork(1));
    for (int threads : {1, 8}) {
        SearchConfig config;
        config.simulations = 3000;
        config.timeLimit = std::chrono::seconds(20);
        config.threads = threads;
        Search search(evaluator, config);
        bool ok = true;
        for (int i = 0; i < 20; ++i) {
            const SearchResult result = search.run(board);
            ok &= result.simulations == 3000 && board.isEmpty(result.bestCell) &&
                  std::fabs(result.value) <= 1.0f;
        }
        check(ok, "search with " + std::to_string(threads) +
                      " threads does exactly its simulations and plays legally");
    }
}

int main() {
    const std::string empty = [] {
        std::string text;
        for (int x = 0; x < kSize; ++x) text += (x ? "," : "") + std::string(kSize, '0');
        return text;
    }();

    Board board = Board::fromProtocol(empty);
    check(board.toMove() == Colour::Red, "Red moves first");

    // Red goes straight down column 0, Blue plays along column 5
    bool early = false, won = false;
    for (int i = 0; i < kSize; ++i) {
        won = board.play(cell(i, 0));
        if (i < kSize - 1) early |= won | board.play(cell(i, 5));
    }
    check(!early && won, "Red wins from top to bottom, and not before");

    board = Board::fromProtocol(empty);
    early = false;
    for (int i = 0; i < kSize; ++i) {
        early |= board.play(cell(i < 5 ? 0 : 10, i));
        won = board.play(cell(5, i));
        if (i < kSize - 1) early |= won;
    }
    check(!early && won, "Blue wins from left to right, and not before");

    board = Board::fromProtocol(empty);
    board.play(cell(1, 2));
    const std::string afterSwap = "SWAP;;0R" + empty.substr(2) + ";3;";
    check(parseRequest(afterSwap).board.toMove() == Colour::Blue, "Blue moves after a swap");
    check(formatMove(cell(3, 10)) == "3,10", "moves are written as x,y");

    for (const std::string& bad : {std::string(""), std::string("CHANGE;0,0;000,000,000;2;")}) {
        bool threw = false;
        try { parseRequest(bad); } catch (const std::invalid_argument&) { threw = true; }
        check(threw, "invalid message is refused: '" + bad + "'");
    }

    // Random games: findWinningMove must agree with trying every move
    std::mt19937 rng(1);
    bool agrees = true;
    for (int game = 0; game < 500; ++game) {
        Board b = Board::fromProtocol(empty);
        while (true) {
            bool canWin = false;
            for (int c = 0; c < kCells; ++c) {
                Board copy = b;
                if (b.isEmpty(c)) canWin |= copy.play(c);
            }
            const int found = b.findWinningMove();
            Board copy = b;
            agrees &= found >= 0 ? b.isEmpty(found) && copy.play(found) : !canWin;

            int c;
            do { c = static_cast<int>(rng() % kCells); } while (!b.isEmpty(c));
            if (b.play(c)) break;
        }
    }
    check(agrees, "findWinningMove agrees with trying every move (500 games)");

    testNetworkShapes();
    testNetworkFiles();
    testConvolution();
    testNetwork();
    testSearch();
    testThreads();

    std::cout << (failures ? "FAILED\n" : "all passed\n");
    return failures ? 1 : 0;
}
