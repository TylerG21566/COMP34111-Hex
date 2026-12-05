#include "mcts/Search.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <mutex>
#include <thread>

namespace hex {

void Search::SpinLock::lock() {
    while (locked_.exchange(true, std::memory_order_acquire)) {
        // Wait without writing, so the waiting threads do not slow the owner
        int spins = 0;
        while (locked_.load(std::memory_order_relaxed)) {
            if (++spins > 64) std::this_thread::yield();
        }
    }
}

SearchResult Search::run(const Board& root) {
    deadline_ = std::chrono::steady_clock::now() + config_.timeLimit;

    SearchResult result;
    result.bestCell = root.findWinningMove();
    if (result.bestCell >= 0) {
        result.value = 1.0f;
        result.proven = true;
        return result;
    }

    const int threads = std::max(1, config_.threads);
    nodes_.clear();  // frees the last move's tree
    nodes_.resize(threads);
    float rootValue;
    nodes_[0].push_back(expand(root, rootValue));
    root_ = nodes_[0].back().get();
    
    addRootNoise();

    // Stop early when a move is proven to win, or at most one does not lose
    simulations_ = 0;
    stop_ = rootDecided();
    std::vector<std::thread> helpers;
    for (int i = 1; i < threads && !stop_; ++i) {
        helpers.emplace_back([this, &root, i] { work(root, nodes_[i]); });
    }
    work(root, nodes_[0]);
    for (std::thread& helper : helpers) helper.join();
    result.simulations = simulations_;

    // A proven win is best and a proven loss is worst. Otherwise play the most
    // visited move; the prior breaks ties. The threads have stopped, so the
    // tree needs no locks.
    auto rank = [](Proof proof) {
        return proof == Proof::Win ? 2 : proof == Proof::None ? 1 : 0;
    };
    const Edge* best = nullptr;
    float valueSum = 0.0f;
    int visits = 0;
    for (int i = 0; i < root_->edgeCount; ++i) {
        const Edge& edge = root_->edges[i];
        if (edge.proof != Proof::Loss) {
            valueSum += edge.valueSum;
            visits += edge.visits;
            result.visits[edge.cell] = edge.visits;
        }
        if (best == nullptr || rank(edge.proof) > rank(best->proof) ||
            (edge.proof == best->proof &&
             (edge.visits > best->visits ||
              (edge.visits == best->visits && edge.prior > best->prior)))) {
            best = &edge;
        }
    }
    result.targetVisits = result.visits;
    if (best == nullptr) return result;
    if (config_.forcedVisits > 0.0f && best->proof == Proof::None) pruneForcedVisits(result, *best);

    result.bestCell = best->cell;
    if (best->proof == Proof::Win) {
        result.value = 1.0f;
    } else if (best->proof == Proof::Loss) {
        result.value = -1.0f;
    } else if (visits > 0) {
        result.value = valueSum / visits;
    }
    // The visit counts mean little when the result is certain: play bestCell
    result.proven = best->proof != Proof::None || openMoves(*root_) <= 1;
    return result;
}

std::unique_ptr<Search::Node> Search::expand(const Board& board, float& value) const {
    const Evaluation evaluation = evaluator_.evaluate(board);
    value = evaluation.value;

    auto node = std::make_unique<Node>();
    for (int cell = 0; cell < kCells; ++cell) {
        if (board.isEmpty(cell)) ++node->edgeCount;
    }
    node->edges = std::make_unique<Edge[]>(node->edgeCount);

    float total = 0.0f;
    int i = 0;
    for (int cell = 0; cell < kCells; ++cell) {
        if (!board.isEmpty(cell)) continue;
        Edge& edge = node->edges[i++];
        edge.cell = static_cast<std::uint8_t>(cell);
        edge.prior = evaluation.policy[cell];
        total += edge.prior;
    }
    for (i = 0; i < node->edgeCount; ++i) {
        Edge& edge = node->edges[i];
        edge.prior = total > 0.0f ? edge.prior / total : 1.0f / node->edgeCount;
    }
    return node;
}

void Search::work(const Board& root, NodeList& nodes) {
    std::vector<Step> path;
    while (!stop_.load(std::memory_order_relaxed)) {
        // Claim a simulation first, so that the limit is never passed
        if (simulations_.fetch_add(1) >= config_.simulations) {
            simulations_.fetch_sub(1);
            stop_ = true;
            break;
        }
        if (!simulate(root, nodes, path)) {
            simulations_.fetch_sub(1);
            std::this_thread::yield();
        }
        if (std::chrono::steady_clock::now() >= deadline_ || rootDecided()) stop_ = true;
    }
}

bool Search::rootDecided() {
    std::lock_guard<SpinLock> guard(root_->lock);
    return hasProvenWin(*root_) || openMoves(*root_) <= 1;
}

bool Search::simulate(const Board& root, NodeList& nodes, std::vector<Step>& path) {
    Board board = root;
    path.clear();
    Node* node = root_;

    // Go down the tree to a new position. Every node in the tree has no winning
    // move, so the moves on the way never end the game.
    while (true) {
        Edge* edge;
        Node* child;
        Proof proof;
        {
            std::lock_guard<SpinLock> guard(node->lock);
            edge = node == root_ ? forcedEdge() : nullptr;
            if (edge == nullptr) edge = selectEdge(*node);
            if (edge == nullptr) {
                // Every move here loses, which another thread has just found.
                // So the move into this node wins.
                if (path.empty()) return false;
                break;
            }
            child = edge->child;
            proof = edge->proof;
            if (child == nullptr && proof == Proof::None) {
                if (edge->expanding) {
                    removeVirtualLosses(path);
                    return false;
                }
                edge->expanding = true;
            }
            ++edge->virtualLosses;
        }
        path.push_back({node, edge});

        if (proof != Proof::None) break;  // backUp() uses the proof
        board.play(edge->cell);
        if (child != nullptr) {
            node = child;
            continue;
        }

        // A new position: this thread expands it
        if (board.findWinningMove() >= 0) {
            {
                std::lock_guard<SpinLock> guard(node->lock);
                edge->expanding = false;
            }
            propagateProof(path, Proof::Loss);
            backUp(path, -1.0f);
            return true;
        }
        float value;
        std::unique_ptr<Node> added = expand(board, value);
        {
            std::lock_guard<SpinLock> guard(node->lock);
            edge->child = added.get();
            edge->expanding = false;
        }
        nodes.push_back(std::move(added));
        backUp(path, -value);
        return true;
    }

    // Stopped at a proven move, or at a node where every move loses
    backUp(path, 1.0f);
    return true;
}

void Search::backUp(const std::vector<Step>& path, float value) const {
    // `value` is for the player who made the last move on the path. What is
    // good for one player is bad for the other.
    for (auto step = path.rbegin(); step != path.rend(); ++step) {
        std::lock_guard<SpinLock> guard(step->node->lock);
        Edge& edge = *step->edge;
        if (edge.proof != Proof::None) value = edge.proof == Proof::Win ? 1.0f : -1.0f;
        edge.virtualLosses -= 1;
        edge.visits += 1;
        edge.valueSum += value;
        value = -value;
    }
}

void Search::removeVirtualLosses(const std::vector<Step>& path) {
    for (const Step& step : path) {
        std::lock_guard<SpinLock> guard(step.node->lock);
        step.edge->virtualLosses -= 1;
    }
}

void Search::propagateProof(const std::vector<Step>& path, Proof proof) {
    for (auto step = path.rbegin(); step != path.rend(); ++step) {
        std::lock_guard<SpinLock> guard(step->node->lock);
        step->edge->proof = proof;
        if (proof == Proof::Win) {
            // The player to move at this node wins, so the move into it loses
            proof = Proof::Loss;
        } else if (openMoves(*step->node) == 0) {
            // Every move at this node loses, so the move into it wins
            proof = Proof::Win;
        } else {
            return;
        }
    }
}

int Search::openMoves(const Node& node) {
    int count = 0;
    for (int i = 0; i < node.edgeCount; ++i) {
        if (node.edges[i].proof != Proof::Loss) ++count;
    }
    return count;
}

bool Search::hasProvenWin(const Node& node) {
    for (int i = 0; i < node.edgeCount; ++i) {
        if (node.edges[i].proof == Proof::Win) return true;
    }
    return false;
}

// Returns null if every move loses. Moves that threads are inside count as
// losses for now (virtual losses).
Search::Edge* Search::selectEdge(const Node& node) const {
    float valueSum = 0.0f;
    int visits = 0;
    for (int i = 0; i < node.edgeCount; ++i) {
        const Edge& edge = node.edges[i];
        if (edge.proof == Proof::Loss) continue;
        valueSum += edge.valueSum - edge.virtualLosses;
        visits += edge.visits + edge.virtualLosses;
    }
    // Unvisited moves are assumed to be as good as the node's average
    const float unvisitedValue = visits > 0 ? valueSum / visits : 0.0f;
    const float explore = config_.cPuct * std::sqrt(static_cast<float>(visits + 1));

    Edge* best = nullptr;
    float bestScore = -std::numeric_limits<float>::infinity();
    for (int i = 0; i < node.edgeCount; ++i) {
        Edge& edge = node.edges[i];
        if (edge.proof == Proof::Loss) continue;
        const int n = edge.visits + edge.virtualLosses;
        const float q = n > 0 ? (edge.valueSum - edge.virtualLosses) / n : unvisitedValue;
        const float score = q + explore * edge.prior / (1 + n);
        if (score > bestScore) {
            bestScore = score;
            best = &edge;
        }
    }
    return best;
}

Search::Edge* Search::forcedEdge() const {
    if (config_.forcedVisits <= 0.0f) return nullptr;
    int total = 0;
    for (int i = 0; i < root_->edgeCount; ++i) {
        const Edge& edge = root_->edges[i];
        if (edge.proof != Proof::Loss) total += edge.visits + edge.virtualLosses;
    }
    // The move furthest below its forced visits
    Edge* chosen = nullptr;
    float mostMissing = 0.0f;
    for (int i = 0; i < root_->edgeCount; ++i) {
        Edge& edge = root_->edges[i];
        if (edge.proof == Proof::Loss) continue;
        const float forced = std::sqrt(config_.forcedVisits * edge.prior * static_cast<float>(total));
        const float missing = forced - static_cast<float>(edge.visits + edge.virtualLosses);
        if (missing > mostMissing) {
            mostMissing = missing;
            chosen = &edge;
        }
    }
    return chosen;
}

// KataGo's policy target pruning. Each move other than the best gives back as
// many of its forced visits as it can while the PUCT rule would still not have
// chosen it over the best move; a move left with 1 visit or none is dropped.
// So the policy learns from the visits the search wanted, not the forced ones.
void Search::pruneForcedVisits(SearchResult& result, const Edge& best) const {
    if (best.visits == 0) return;
    int total = 0;
    for (int i = 0; i < root_->edgeCount; ++i) {
        const Edge& edge = root_->edges[i];
        if (edge.proof != Proof::Loss) total += edge.visits;
    }
    const float explore = config_.cPuct * std::sqrt(static_cast<float>(total + 1));
    const float bestScore = best.valueSum / static_cast<float>(best.visits) +
                            explore * best.prior / static_cast<float>(1 + best.visits);
    for (int i = 0; i < root_->edgeCount; ++i) {
        const Edge& edge = root_->edges[i];
        if (&edge == &best || edge.proof == Proof::Loss || edge.visits == 0) continue;
        const float q = edge.valueSum / static_cast<float>(edge.visits);
        if (q >= bestScore) continue;  // would be chosen even with no visits: keep them all
        const int forced =
            static_cast<int>(std::sqrt(config_.forcedVisits * edge.prior * static_cast<float>(total)));
        // PUCT: q + explore * prior / (1 + n) stays below bestScore for n at least this
        const float needed = explore * edge.prior / (bestScore - q) - 1.0f;
        const int fewest = static_cast<int>(std::ceil(std::min(needed, static_cast<float>(edge.visits))));
        int keep = std::clamp(std::max(fewest, edge.visits - forced), 0, edge.visits);
        if (keep <= 1) keep = 0;
        result.targetVisits[edge.cell] = keep;
    }
}

void Search::addRootNoise() {
    if (config_.noiseFraction <= 0.0f || root_->edgeCount == 0) return;
    // Dirichlet(alpha) = independent Gamma(alpha, 1) samples, normalised.
    // double, because with alpha = 0.08 most samples are tiny and float can round them to 0.
    std::gamma_distribution<double> gamma(config_.noiseAlpha, 1.0);
    std::vector<double> noise(root_->edgeCount);
    double total = 0.0;
    for (double& n : noise) total += n = gamma(rng_);
    if (total <= 0.0) return;
    const float f = config_.noiseFraction;
    for (int i = 0; i < root_->edgeCount; ++i) {
        Edge& edge = root_->edges[i];
        edge.prior = (1.0f - f) * edge.prior + f * static_cast<float>(noise[i] / total);
    }
}

}  // namespace hex
