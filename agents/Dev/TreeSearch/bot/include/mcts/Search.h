#pragma once

#include <array>
#include <atomic>
#include <bitset>
#include <chrono>
#include <cstdint>
#include <memory>
#include <random>
#include <vector>

#include "evaluation/Evaluator.h"
#include "evaluation/PlayoutEvaluator.h"
#include "game/Board.h"

namespace hex {

struct SearchConfig {
    int simulations = 10000;                    // per move, at most, over all threads
    std::chrono::milliseconds timeLimit{1000};  // per move, at most
    std::chrono::milliseconds maxTimeLimit{0};  // extra cap if root is contested
    bool earlyStop = false;
    float cPuct = 1.5f;                         // exploration strength
    int threads = 8;                            // marked games give a bot 8 CPUs
    std::uint64_t seed = 0;
    // Use virtual connections (game/Connections.h): treat positions where a
    // side has one as decided, and search only the moves that stop the
    // opponent's threats to make one
    bool connections = true;
    // ... and use H-search (game/HSearch.h), which finds far more but is much
    // slower, at the root and at each position once its move has this many visits
    int knowledgeAfter = 1000;
    // Fill in dead and captured cells (game/Inferior.h) before looking at a
    // position, and never search moves into them
    bool inferior = true;
    // Only with playouts (PlayoutEvaluator):
    int expandAfter = 4;            // a move's position gets a node after this many visits
    float raveEquivalence = 1000;   // visits at which a move's own results and RAVE weigh the same
};

struct SearchResult {
    int bestCell = -1;
    float value = 0.0f;  // for the side to move: -1 (loss) to 1 (win)
    int simulations = 0;
    // Visits of each root move, by board cell
    // Proven losing moves are left at 0
    std::array<int, kCells> visits{};
    bool proven = false;
};

// Monte Carlo tree search with the PUCT rule, as in AlphaZero: leaves are
// scored by the evaluator. Results that are certain replace the evaluator's
// estimates (MCTS-Solver).
//
// With a PlayoutEvaluator, leaves are scored by a random playout instead, as
// in MoHex: a position gets a node only after a few visits, and each move also
// keeps RAVE statistics (the results of every simulation in which its player
// played that cell later on), which give each move a rough value early.
//
// Several threads search one shared tree. While a thread is inside a move, the
// move counts as a loss for it (a "virtual loss"), so the other threads spread
// out over other moves. The tree is rebuilt for each move, and the threads only
// exist during run(), so nothing runs during the opponent's turn.
class Search {
public:
    // The evaluator is called from several threads at once.
    Search(const Evaluator& evaluator, SearchConfig config)
        : evaluator_(evaluator), playouts_(evaluator.playouts()), config_(config),
          rng_(config.seed) {}

    void setTimeLimits(std::chrono::milliseconds timeLimit,
                       std::chrono::milliseconds maxTimeLimit = std::chrono::milliseconds{0}) {
        config_.timeLimit = timeLimit;
        config_.maxTimeLimit = maxTimeLimit;
    }

    // The board must have an empty cell and no winner.
    SearchResult run(const Board& root);

private:
    // Whether the player who makes a move is certain to win or lose after it
    enum class Proof : std::uint8_t { None, Win, Loss };

    // A lock for the short time a thread reads or updates a node's moves
    class SpinLock {
    public:
        void lock();
        void unlock() { locked_.store(false, std::memory_order_release); }

    private:
        std::atomic<bool> locked_{false};
    };

    struct Node;

    // A move out of a node. Values are for the player who makes the move. Only
    // `cell` and `prior` may be read without holding the node's lock.
    struct Edge {
        float prior = 0.0f;
        float valueSum = 0.0f;
        int visits = 0;
        int virtualLosses = 0;    // threads inside this move now
        float raveSum = 0.0f;
        int raveVisits = 0;
        Node* child = nullptr;    // null until expanded
        std::uint8_t cell = 0;
        Proof proof = Proof::None;
        bool expanding = false;   // a thread is evaluating the position after it
    };
    struct Node {
        SpinLock lock;
        std::unique_ptr<Edge[]> edges;
        int edgeCount = 0;
        std::atomic<bool> knowledge{false};  // H-search has been run here
    };
    struct Step {
        Node* node;
        Edge* edge;
    };
    using NodeList = std::vector<std::unique_ptr<Node>>;

    // A node for `board`, which must have no winning move, with a move for
    // each cell in `allowed` (empty cells only). `value` is set to the
    // evaluator's value for the side to move.
    std::unique_ptr<Node> expand(const Board& board, float& value,
                                 const std::bitset<kCells>& allowed) const;
    // The position with its inferior cells filled in, if config_.inferior
    Board reduce(const Board& board) const;
    // The cells worth searching at `board`: those that stop the opponent's
    // threats to connect (mustPlay), or every empty cell
    std::bitset<kCells> movesToSearch(const Board& board) const;
    // Runs H-search at `board` (with its inferior cells filled in), the position at `node`. Returns Win or Loss if
    // that decides the move into it; otherwise marks the moves that do not
    // stop the opponent's threats as losses.
    Proof addKnowledge(const Board& board, Node& node) const;
    // One thread's share of the search. `nodes` keeps the nodes it adds.
    void work(const Board& root, NodeList& nodes, std::uint64_t seed);
    // Returns false if it gave up because another thread was expanding the
    // same position.
    bool simulate(const Board& root, NodeList& nodes, std::vector<Step>& path, Rng& rng,
                  std::array<Colour, kCells>& filled);
    // These take the locks themselves. `filled` is the playout's full board,
    // for RAVE, or null.
    void backUp(const std::vector<Step>& path, float value,
                const std::array<Colour, kCells>* filled = nullptr) const;
    static void removeVirtualLosses(const std::vector<Step>& path);
    // Records the proof on the last move of the path and follows it up the tree
    static void propagateProof(const std::vector<Step>& path, Proof proof);
    bool rootDecided();
    std::chrono::steady_clock::time_point currentDeadline() const;
    bool pastDeadline(std::chrono::steady_clock::time_point now);
    bool leaderUncatchable(std::chrono::steady_clock::time_point now);
    // These need the node's lock
    bool rootUnstableLocked() const;
    Edge* selectEdge(const Node& node) const;
    static int openMoves(const Node& node);
    static bool hasProvenWin(const Node& node);

    const Evaluator& evaluator_;
    const PlayoutEvaluator* playouts_;  // null without playouts (UniformEvaluator)
    SearchConfig config_;
    Colour rootToMove_ = Colour::Red;
    Node* root_ = nullptr;
    std::vector<NodeList> nodes_;  // the tree: one list per thread
    std::chrono::steady_clock::time_point start_;
    std::chrono::steady_clock::time_point maxDeadline_;
    std::atomic<std::int64_t> deadlineNs_{0};
    std::atomic<bool> extended_{false};
    std::atomic<int> simulations_{0};
    std::atomic<bool> stop_{false};

    std::mt19937_64 rng_;
};

}  // namespace hex
