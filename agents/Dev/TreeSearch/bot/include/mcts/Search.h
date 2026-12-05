#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <random>
#include <vector>

#include "evaluation/Evaluator.h"
#include "game/Board.h"

namespace hex {

struct SearchConfig {
    int simulations = 10000;                    // per move, at most, over all threads
    std::chrono::milliseconds timeLimit{1000};  // per move, at most
    float cPuct = 1.5f;                         // exploration strength
    int threads = 8;                            // marked games give a bot 8 CPUs
    // Self-play vars - Noise mixed into the root priors so gamesvary
    float noiseFraction = 0.0f;
    float noiseAlpha = 0.08f;
    // Self-play: forced visits at the root (KataGo). A root move with prior P
    // gets at least sqrt(forcedVisits * P * root visits) visits, so moves the
    // noise favours are really tried. 0 turns it off; KataGo uses 2.
    float forcedVisits = 0.0f;
    std::uint64_t seed = 0;
};

struct SearchResult {
    int bestCell = -1;
    float value = 0.0f;  // for the side to move: -1 (loss) to 1 (win)
    int simulations = 0;
    // Visits of each root move, by board cell
    // Proven losing moves are left at 0
    std::array<int, kCells> visits{};
    // The visits to train the policy on: `visits` with the forced visits taken
    // back out (KataGo's policy target pruning). The same as `visits` when
    // forcedVisits is 0.
    std::array<int, kCells> targetVisits{};
    bool proven = false;
};

// Monte Carlo tree search with the PUCT rule, as in AlphaZero: leaves are
// scored by the evaluator and there are no random playouts. Results that are
// certain replace the evaluator's estimates (MCTS-Solver).
//
// Several threads search one shared tree. While a thread is inside a move, the
// move counts as a loss for it (a "virtual loss"), so the other threads spread
// out over other moves. The tree is rebuilt for each move, and the threads only
// exist during run(), so nothing runs during the opponent's turn.
class Search {
public:
    // The evaluator is called from several threads at once.
    Search(const Evaluator& evaluator, SearchConfig config)
        : evaluator_(evaluator), config_(config), rng_(config.seed) {}

    // The board must have an empty cell and no winner.
    SearchResult run(const Board& root);

    // Changes apply from the next run(): self-play varies them move by move
    SearchConfig& config() { return config_; }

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
        Node* child = nullptr;    // null until expanded
        std::uint8_t cell = 0;
        Proof proof = Proof::None;
        bool expanding = false;   // a thread is evaluating the position after it
    };
    struct Node {
        SpinLock lock;
        std::unique_ptr<Edge[]> edges;
        int edgeCount = 0;
    };
    struct Step {
        Node* node;
        Edge* edge;
    };
    using NodeList = std::vector<std::unique_ptr<Node>>;

    // A node for `board`, which must have no winning move. `value` is set to
    // the evaluator's value for the side to move.
    std::unique_ptr<Node> expand(const Board& board, float& value) const;
    // One thread's share of the search. `nodes` keeps the nodes it adds.
    void work(const Board& root, NodeList& nodes);
    // Returns false if it gave up because another thread was expanding the
    // same position.
    bool simulate(const Board& root, NodeList& nodes, std::vector<Step>& path);
    // These take the locks themselves
    void backUp(const std::vector<Step>& path, float value) const;
    static void removeVirtualLosses(const std::vector<Step>& path);
    // Records the proof on the last move of the path and follows it up the tree
    static void propagateProof(const std::vector<Step>& path, Proof proof);
    bool rootDecided();
    // These need the node's lock
    Edge* selectEdge(const Node& node) const;
    // A root move that is short of its forced visits, or null (needs the root's lock)
    Edge* forcedEdge() const;
    // Fills result.targetVisits from the root's visits (after the search)
    void pruneForcedVisits(SearchResult& result, const Edge& best) const;
    static int openMoves(const Node& node);
    static bool hasProvenWin(const Node& node);

    const Evaluator& evaluator_;
    SearchConfig config_;
    Node* root_ = nullptr;
    std::vector<NodeList> nodes_;  // the tree: one list per thread
    std::chrono::steady_clock::time_point deadline_;
    std::atomic<int> simulations_{0};
    std::atomic<bool> stop_{false};

    void addRootNoise();
    std::mt19937_64 rng_;
};

}  // namespace hex
