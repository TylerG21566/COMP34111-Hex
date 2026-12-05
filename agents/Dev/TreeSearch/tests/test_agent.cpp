// Run from agents/Dev:
//   g++ -std=c++20 -O2 -Wall -Wextra -pthread -I TreeSearch/bot/include -o /tmp/test_agent TreeSearch/tests/test_agent.cpp TreeSearch/bot/src/*/*.cpp && /tmp/test_agent

#include <chrono>
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "evaluation/Patterns.h"
#include "evaluation/PlayoutEvaluator.h"
#include "game/Connections.h"
#include "game/HSearch.h"
#include "game/Inferior.h"
#include "game/Opening.h"
#include "mcts/Search.h"
#include "mcts/TimeManager.h"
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

// Red: a chain of bridges down the board, with edge templates at both ends.
// Blue: 5 stones on column 10, out of the way, plus `extra` cells.
static Board bridgeChain(std::initializer_list<int> extra) {
    std::string text;
    for (int x = 0; x < kSize; ++x) text += (x ? "," : "") + std::string(kSize, '0');
    auto put = [&](int c, char colour) { text[c / kSize * (kSize + 1) + c % kSize] = colour; };
    for (int c : {cell(1, 6), cell(3, 5), cell(5, 4), cell(7, 3), cell(9, 2)}) put(c, 'R');
    for (int x : {0, 2, 4, 6, 8}) put(cell(x, 10), 'B');
    for (int c : extra) put(c, 'B');
    return Board::fromProtocol(text);
}

static void testConnections() {
    const Board chain = bridgeChain({});
    check(hasVirtualConnection(chain, Colour::Red) && !hasVirtualConnection(chain, Colour::Blue),
          "connections: a chain of bridges and edge templates connects");

    // Blue has cut into the bridge between (1,6) and (3,5): (2,5) is the only repair
    const Board cut = bridgeChain({cell(2, 6)});
    check(!hasVirtualConnection(cut, Colour::Red), "connections: a bridge cut into is not a connection");
    check(!hasVirtualConnection(bridgeChain({cell(0, 6)}), Colour::Red),
          "connections: an edge template cut into is not a connection");

    // Without the stone at (5,4), Red threatens to complete the chain there.
    // Blue must play at (5,4) or in the cells that move would rely on.
    std::string gap = "";
    for (int x = 0; x < kSize; ++x) gap += (x ? "," : "") + std::string(kSize, '0');
    auto put = [&](int c, char colour) { gap[c / kSize * (kSize + 1) + c % kSize] = colour; };
    for (int c : {cell(1, 6), cell(3, 5), cell(7, 3), cell(9, 2)}) put(c, 'R');
    for (int c : {cell(0, 10), cell(2, 10), cell(4, 10)}) put(c, 'B');
    const std::bitset<kCells> must = mustPlay(Board::fromProtocol(gap));
    check(must[cell(5, 4)] && !must[cell(0, 0)] && must.count() < 20,
          "connections: must-play keeps the cells that stop a threat, and few others");

    // Red threatens (10,5) and (9,3): Blue cannot stop both
    std::string doubled = nearlyWonByRed(false);
    doubled[10 * (kSize + 1) + 4] = 'B';
    doubled[8 * (kSize + 1) + 0] = '0';
    check(mustPlay(Board::fromProtocol(doubled)).none(), "connections: must-play is empty against two threats");

    for (const std::string name : {"uniform", "playout"}) {
        const auto evaluator = makeEvaluator(name);
        SearchConfig config;
        config.simulations = 5000;
        Search search(*evaluator, config);
        const SearchResult result = search.run(cut);
        check(result.bestCell == cell(2, 5) && result.proven && result.value == 1.0f,
              name + " search repairs a cut bridge and knows it has won");
    }
}

static void testHSearch() {
    check(hSearch(bridgeChain({}), Colour::Red).connected, "H-search: finds a chain of bridges");
    check(!hSearch(bridgeChain({cell(2, 6)}), Colour::Red).connected, "H-search: a cut bridge is not a connection");

    // Red: column 5 from row 2 down to the bottom. Joining the top needs the
    // third-row edge template (the ziggurat): 8 empty cells.
    std::string text;
    for (int x = 0; x < kSize; ++x) text += (x ? "," : "") + std::string(kSize, '0');
    auto put = [&](int c, char colour) { text[c / kSize * (kSize + 1) + c % kSize] = colour; };
    for (int x = 2; x < kSize; ++x) put(cell(x, 5), 'R');
    for (int x = 0; x < 8; ++x) put(cell(x, x < 4 ? 0 : 10), 'B');
    const HSearchResult zig = hSearch(Board::fromProtocol(text), Colour::Red);
    check(zig.connected && zig.carrier.count() == 8, "H-search: finds the ziggurat edge template");
}

// A board from stones given as {cell, 'R' or 'B'}
static Board withStones(std::initializer_list<std::pair<int, char>> stones) {
    std::string text;
    for (int x = 0; x < kSize; ++x) text += (x ? "," : "") + std::string(kSize, '0');
    for (const auto& [c, colour] : stones) text[c / kSize * (kSize + 1) + c % kSize] = colour;
    return Board::fromProtocol(text);
}

static void testInferior() {
    check(inferiorCells(Board()).moves.count() == kCells, "inferior: nothing is pruned on an empty board");

    // (5,5) has Red on four sides in a row: its colour cannot matter
    const InferiorResult dead = inferiorCells(withStones({{cell(5, 6), 'R'}, {cell(4, 6), 'R'}, {cell(4, 5), 'R'},
        {cell(5, 4), 'R'}, {cell(0, 0), 'B'}, {cell(0, 10), 'B'}, {cell(10, 0), 'B'}, {cell(10, 10), 'B'}}));
    check(!dead.moves[cell(5, 5)] && dead.moves[cell(6, 6)], "inferior: a cell walled in by one colour is dead");

    // Red on the second row: the two cells between it and Red's side are Red's
    const InferiorResult edge = inferiorCells(withStones({{cell(1, 5), 'R'}, {cell(8, 8), 'B'}}));
    check(edge.filled.at(cell(0, 5)) == Colour::Red && edge.filled.at(cell(0, 6)) == Colour::Red &&
              edge.moves.count() == kCells - 4,
          "inferior: Red captures the two cells between its stone and its side");
}

// A move's features must not change when the board is turned 180 degrees, or
// transposed with the colours swapped (which swaps the players' roles)
static void testPatterns() {
    std::mt19937 rng(7);
    bool same = true;
    for (int trial = 0; trial < 300 && same; ++trial) {
        Board board, turned, swapped;
        // Random stones, either side to move, and a last move
        const bool redToMove = trial % 2 == 0;
        for (Board* b : {&board, &turned, &swapped}) {
            if (!redToMove == (b != &swapped)) b->play(0);  // only to set who moves; filled over below
        }
        auto at = [](int x, int y) { return x * kSize + y; };
        for (int x = 0; x < kSize; ++x) {
            for (int y = 0; y < kSize; ++y) {
                const int roll = static_cast<int>(rng() % 3);
                const Colour c = roll == 0 ? Colour::Empty : roll == 1 ? Colour::Red : Colour::Blue;
                board.fill(at(x, y), c);
                turned.fill(at(kSize - 1 - x, kSize - 1 - y), c);
                swapped.fill(at(y, x), c == Colour::Empty ? c : opposite(c));
            }
        }
        const int lx = static_cast<int>(rng() % kSize), ly = static_cast<int>(rng() % kSize);
        board.setLastMove(at(lx, ly));
        turned.setLastMove(at(kSize - 1 - lx, kSize - 1 - ly));
        swapped.setLastMove(at(ly, lx));
        for (int x = 0; x < kSize; ++x) {
            for (int y = 0; y < kSize; ++y) {
                const MoveFeatures a = moveFeatures(board, at(x, y));
                const MoveFeatures b = moveFeatures(turned, at(kSize - 1 - x, kSize - 1 - y));
                const MoveFeatures c = moveFeatures(swapped, at(y, x));
                for (const MoveFeatures& o : {b, c}) {
                    same &= a.shape12 == o.shape12 && a.shape6 == o.shape6 && a.local == o.local && a.line == o.line;
                }
            }
        }
    }
    check(same, "patterns: the same when the board is turned, or transposed with colours swapped");
}

// The search must find forced results even when the evaluator knows nothing.
static void testSearch(const std::string& name) {
    const auto evaluator = makeEvaluator(name);
    bool findsWin = true, findsBlock = true, provesWin = true, seesLoss = true;
    for (int seed = 0; seed < 20; ++seed) {
        SearchConfig config;
        config.seed = static_cast<std::uint64_t>(seed);
        Search search(*evaluator, config);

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

        // Without (9,5), that cell threatens both (10,4) and (10,5)
        std::string fork = nearlyWonByRed(true);
        fork[9 * (kSize + 1) + 5] = '0';
        fork[10 * (kSize + 1) + 0] = '0';
        Board forkBoard = Board::fromProtocol(fork);
        if (forkBoard.toMove() != Colour::Red) { provesWin = false; break; }
        SearchConfig longConfig = config;
        longConfig.simulations = 100000;
        longConfig.timeLimit = std::chrono::seconds(20);
        Search longSearch(*evaluator, longConfig);
        provesWin &= longSearch.run(forkBoard).value == 1.0f;

        // Blue cannot stop both (10,4) and (10,5), but must still play legally.
        // The search stops at the last unproven move, so its value is not checked.
        Board lost = Board::fromProtocol(nearlyWonByRed(false));
        if (lost.toMove() != Colour::Blue) { seesLoss = false; break; }
        const SearchResult result = search.run(lost);
        seesLoss &= result.bestCell >= 0 && lost.isEmpty(result.bestCell);
    }
    check(findsWin, name + " search plays a win in one (20 seeds)");
    check(findsBlock, name + " search blocks a loss in one (20 seeds)");
    check(provesWin, name + " search proves a double threat wins (20 seeds)");
    check(seesLoss, name + " search plays a legal move when every move loses (20 seeds)");
}

// One thread and several threads search the same way, and stop at the limit.
static void testThreads(const std::string& name) {
    std::string text;
    for (int x = 0; x < kSize; ++x) text += (x ? "," : "") + std::string(kSize, '0');
    text[1 * (kSize + 1) + 2] = 'R';
    const Board board = Board::fromProtocol(text);
    const auto evaluator = makeEvaluator(name);
    for (int threads : {1, 8}) {
        SearchConfig config;
        config.simulations = 3000;
        config.timeLimit = std::chrono::seconds(20);
        config.threads = threads;
        Search search(*evaluator, config);
        bool ok = true;
        for (int i = 0; i < 20; ++i) {
            const SearchResult result = search.run(board);
            ok &= result.simulations == 3000 && board.isEmpty(result.bestCell) &&
                  std::fabs(result.value) <= 1.0f;
        }
        check(ok, name + " search with " + std::to_string(threads) +
                      " threads does exactly its simulations and plays legally");
    }
}

static void testEarlyStop() {
    // Saving the bridge at (5,4) dominates, while the game stays far from proven
    Board board;
    for (int c : {cell(4, 5), cell(0, 10), cell(6, 4), cell(5, 5)}) board.play(c);
    const auto evaluator = makeEvaluator("playout");

    SearchConfig full;
    full.simulations = 8000;
    full.timeLimit = std::chrono::seconds(20);
    full.threads = 4;
    Search fullSearch(*evaluator, full);
    const SearchResult fullResult = fullSearch.run(board);

    SearchConfig early = full;
    early.earlyStop = true;
    Search earlySearch(*evaluator, early);
    const SearchResult earlyResult = earlySearch.run(board);

    check(!fullResult.proven && fullResult.simulations == 8000,
          "early stop: disabled by default for fixed-simulation runs");
    check(earlyResult.simulations >= 2048 && earlyResult.simulations < 8000 &&
              earlyResult.bestCell == cell(5, 4) && earlyResult.bestCell == fullResult.bestCell,
          "early stop: stops early once the leading move cannot be caught");

    SearchConfig timed;
    timed.simulations = 100000000;
    timed.timeLimit = std::chrono::milliseconds(800);
    timed.earlyStop = true;
    timed.threads = 8;
    Search timedSearch(*evaluator, timed);
    const auto t0 = std::chrono::steady_clock::now();
    const SearchResult timedResult = timedSearch.run(board);
    const auto elapsedMs =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    check(elapsedMs < 700 && timedResult.bestCell == cell(5, 4),
          "early stop: saves wall-clock time under a move timer");
}

static void testTimeManager() {
    TimeManager manager;
    const MoveBudget opening = manager.allocate(3);
    const MoveBudget midgame = manager.allocate(20);
    check(midgame.timeLimit > opening.timeLimit && midgame.maxTimeLimit > midgame.timeLimit,
          "time manager: allocates more time in the middle game than the opening");

    manager.record(std::chrono::seconds(280));
    const MoveBudget lowClock = manager.allocate(24);
    check(lowClock.maxTimeLimit <= std::chrono::milliseconds(1250),
          "time manager: clamps move budget when the match clock is low");

    const MoveBudget restarted = manager.allocate(3);
    check(restarted.timeLimit == opening.timeLimit,
          "time manager: resets budgets when a new game starts");

    const auto evaluator = makeEvaluator("playout");
    SearchConfig config;
    config.simulations = 100000000;
    config.timeLimit = std::chrono::milliseconds(150);
    config.maxTimeLimit = std::chrono::milliseconds(500);
    config.earlyStop = false;
    config.threads = 4;
    Search search(*evaluator, config);

    Board stable;
    for (int c : {cell(4, 5), cell(0, 10), cell(6, 4), cell(5, 5)}) stable.play(c);
    const auto t0 = std::chrono::steady_clock::now();
    search.run(stable);
    const auto stableMs =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();

    Board contested;
    for (int c : {cell(3, 5), cell(0, 0), cell(5, 5), cell(10, 10), cell(7, 5)}) contested.play(c);
    const auto t1 = std::chrono::steady_clock::now();
    search.run(contested);
    const auto contestedMs =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t1).count();

    check(stableMs < 350 && contestedMs >= 450,
          "time manager: extends search on contested roots and not on stable ones");
}

static void testOpening() {
    bool symmetric = true;
    for (int c = 0; c < kCells; ++c) {
        Board a, b;
        a.play(c);
        b.play(kCells - 1 - c);
        symmetric &= shouldSwapOpening(a) == shouldSwapOpening(b);
    }
    check(symmetric, "opening: swap table is symmetric under 180-degree rotation");

    Board ownOpening;
    ownOpening.play(kOpeningCell);
    check(kOpeningCell >= 0 && kOpeningCell < kCells && !shouldSwapOpening(ownOpening),
          "opening: Red's opening move does not hand Blue a profitable swap");

    Board centre, acuteStar, sideEdge, topEdge, twoStones;
    centre.play(cell(5, 5));
    acuteStar.play(cell(1, 9));
    sideEdge.play(cell(5, 0));
    topEdge.play(cell(0, 5));
    twoStones.play(cell(5, 5));
    twoStones.play(cell(4, 4));
    check(shouldSwapOpening(centre) && shouldSwapOpening(acuteStar),
          "opening: swaps strong central and short-diagonal openings");
    check(!shouldSwapOpening(sideEdge) && !shouldSwapOpening(topEdge) &&
              !shouldSwapOpening(Board()) && !shouldSwapOpening(twoStones),
          "opening: declines weak edge moves and non-opening boards");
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

    testConnections();
    testHSearch();
    testInferior();
    testPatterns();
    for (const std::string name : {"uniform", "playout"}) {
        testSearch(name);
        testThreads(name);
    }
    testEarlyStop();
    testTimeManager();
    testOpening();

    std::cout << (failures ? "FAILED\n" : "all passed\n");
    return failures ? 1 : 0;
}
