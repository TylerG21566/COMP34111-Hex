#include "mcts/Search.h"

#include "game/Connections.h"
#include "game/HSearch.h"
#include "game/Inferior.h"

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
    start_ = std::chrono::steady_clock::now();
    const auto baseNs = std::chrono::duration_cast<std::chrono::nanoseconds>(config_.timeLimit).count();
    deadlineNs_.store(baseNs, std::memory_order_relaxed);
    const auto maxLimit = std::max(config_.timeLimit, config_.maxTimeLimit);
    maxDeadline_ = start_ + maxLimit;
    extended_.store(maxLimit <= config_.timeLimit, std::memory_order_relaxed);

    SearchResult result;
    result.bestCell = root.findWinningMove();
    if (result.bestCell >= 0) {
        result.value = 1.0f;
        result.proven = true;
        return result;
    }

    const int threads = std::max(1, config_.threads);
    rootToMove_ = root.toMove();
    const std::uint64_t seed = rng_();
    nodes_.clear();  // frees the last move's tree
    nodes_.resize(threads);
    float rootValue;
    const Board view = reduce(root);
    std::bitset<kCells> rootMoves = movesToSearch(view);
    if (config_.connections) {
        const HSearchResult theirs = hSearch(view, opposite(view.toMove()));
        if (theirs.connected) {
            rootMoves.reset();
        } else {
            rootMoves &= theirs.mustPlay;
        }
    }
    if (rootMoves.none()) {
        // Every move loses. Resist as long as possible: block a win in one if
        // there is one, else search every move.
        rootMoves = winsAtOnce(root, opposite(root.toMove()));
        if (rootMoves.none()) {
            for (int cell = 0; cell < kCells; ++cell) rootMoves[cell] = root.isEmpty(cell);
        }
    }
    nodes_[0].push_back(expand(view, rootValue, rootMoves));
    root_ = nodes_[0].back().get();

    // Stop early when a move is proven to win, or at most one does not lose
    simulations_ = 0;
    stop_ = rootDecided();
    std::vector<std::thread> helpers;
    for (int i = 1; i < threads && !stop_; ++i) {
        helpers.emplace_back([this, &root, i, seed] { work(root, nodes_[i], seed + i); });
    }
    work(root, nodes_[0], seed);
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
    if (best == nullptr) return result;

    result.bestCell = best->cell;
    if (best->proof == Proof::Win) {
        result.value = 1.0f;
    } else if (best->proof == Proof::Loss) {
        result.value = -1.0f;
    } else if (best->visits > 0) {
        result.value = best->valueSum / best->visits;
    } else if (visits > 0) {
        result.value = valueSum / visits;
    }
    // The visit counts mean little when the result is certain: play bestCell
    result.proven = best->proof != Proof::None || openMoves(*root_) <= 1;
    return result;
}

Board Search::reduce(const Board& board) const {
    return config_.inferior ? inferiorCells(board).filled : board;
}

std::bitset<kCells> Search::movesToSearch(const Board& board) const {
    if (config_.connections) return mustPlay(board);
    std::bitset<kCells> moves;
    for (int cell = 0; cell < kCells; ++cell) moves[cell] = board.isEmpty(cell);
    return moves;
}

Search::Proof Search::addKnowledge(const Board& position, Node& node) const {
    const Board board = reduce(position);
    const HSearchResult theirs = hSearch(board, opposite(board.toMove()));
    if (theirs.connected) return Proof::Win;    // the player who just moved has won
    const HSearchResult ours = hSearch(board, board.toMove());
    if (ours.connected) return Proof::Loss;     // the player to move has
    std::lock_guard<SpinLock> guard(node.lock);
    int open = 0;
    for (int i = 0; i < node.edgeCount; ++i) {
        Edge& edge = node.edges[i];
        if (edge.proof == Proof::None && !theirs.mustPlay[edge.cell]) edge.proof = Proof::Loss;
        if (edge.proof != Proof::Loss) ++open;
    }
    return open == 0 ? Proof::Win : Proof::None;
}

std::unique_ptr<Search::Node> Search::expand(const Board& board, float& value,
                                             const std::bitset<kCells>& allowed) const {
    const Evaluation evaluation = evaluator_.evaluate(board);
    value = evaluation.value;

    auto node = std::make_unique<Node>();
    node->edgeCount = static_cast<int>(allowed.count());
    node->edges = std::make_unique<Edge[]>(node->edgeCount);

    float total = 0.0f;
    int i = 0;
    for (int cell = 0; cell < kCells; ++cell) {
        if (!allowed[cell]) continue;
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

void Search::work(const Board& root, NodeList& nodes, std::uint64_t seed) {
    std::vector<Step> path;
    Rng rng(seed);
    std::array<Colour, kCells> filled;
    while (!stop_.load(std::memory_order_relaxed)) {
        // Claim a simulation first, so that the limit is never passed
        const int index = simulations_.fetch_add(1);
        if (index >= config_.simulations) {
            simulations_.fetch_sub(1);
            stop_ = true;
            break;
        }
        // Retry until it runs: giving the claim back could leave the count
        // short, if another thread has already stopped at the limit
        bool finished = false;
        while (!(finished = simulate(root, nodes, path, rng, filled))) {
            if (pastDeadline(std::chrono::steady_clock::now()) || rootDecided()) break;
            std::this_thread::yield();
        }
        if (!finished) simulations_.fetch_sub(1);
        const auto now = std::chrono::steady_clock::now();
        if (pastDeadline(now) || rootDecided() ||
            (config_.earlyStop && index >= 2048 && (index & 511) == 0 && leaderUncatchable(now))) {
            stop_ = true;
        }
    }
}

bool Search::rootDecided() {
    std::lock_guard<SpinLock> guard(root_->lock);
    return hasProvenWin(*root_) || openMoves(*root_) <= 1;
}

std::chrono::steady_clock::time_point Search::currentDeadline() const {
    return start_ + std::chrono::nanoseconds(deadlineNs_.load(std::memory_order_acquire));
}

bool Search::pastDeadline(std::chrono::steady_clock::time_point now) {
    if (now < currentDeadline()) return false;
    if (now >= maxDeadline_ || extended_.load(std::memory_order_acquire)) return true;

    std::lock_guard<SpinLock> guard(root_->lock);
    if (now < currentDeadline()) return false;
    if (extended_.load(std::memory_order_relaxed)) return true;
    const bool extend = rootUnstableLocked();
    if (extend) {
        const auto maxNs =
            std::chrono::duration_cast<std::chrono::nanoseconds>(maxDeadline_ - start_).count();
        deadlineNs_.store(maxNs, std::memory_order_release);
    }
    extended_.store(true, std::memory_order_release);
    return !extend;
}

bool Search::rootUnstableLocked() const {
    if (hasProvenWin(*root_) || openMoves(*root_) <= 1) return false;

    const Edge* first = nullptr;
    int secondVisits = 0;
    for (int i = 0; i < root_->edgeCount; ++i) {
        const Edge& edge = root_->edges[i];
        if (edge.proof == Proof::Loss) continue;
        if (first == nullptr || edge.visits > first->visits) {
            if (first != nullptr) secondVisits = first->visits;
            first = &edge;
        } else if (edge.visits > secondVisits) {
            secondVisits = edge.visits;
        }
    }
    if (first == nullptr || first->visits == 0) return false;

    if (secondVisits * 10 >= first->visits * 7) return true;
    const float firstQ = first->valueSum / first->visits;
    if (firstQ < -0.2f && firstQ > -0.9f) return true;  // behind, but not dead lost

    const int minVisits = std::max(32, first->visits / 10);
    for (int i = 0; i < root_->edgeCount; ++i) {
        const Edge& edge = root_->edges[i];
        if (&edge == first || edge.proof == Proof::Loss || edge.visits < minVisits) continue;
        if (edge.valueSum / edge.visits > firstQ + 0.01f) return true;
    }
    return false;
}

bool Search::leaderUncatchable(std::chrono::steady_clock::time_point now) {
    const int done = simulations_.load(std::memory_order_relaxed);
    if (done <= 0) return false;

    double remaining = static_cast<double>(std::max(0, config_.simulations - done));
    const double elapsed = std::chrono::duration<double>(now - start_).count();
    const double left = std::chrono::duration<double>(currentDeadline() - now).count();
    if (left <= 0.0) return true;
    if (elapsed > 1e-6) {
        // 25% buffer in case playouts speed up deeper in the tree
        remaining = std::min(remaining, 1.25 * static_cast<double>(done) * (left / elapsed));
    }

    std::lock_guard<SpinLock> guard(root_->lock);
    const Edge* first = nullptr;
    int secondVisits = 0;
    for (int i = 0; i < root_->edgeCount; ++i) {
        const Edge& edge = root_->edges[i];
        if (edge.proof == Proof::Loss) continue;
        if (first == nullptr || edge.visits > first->visits) {
            if (first != nullptr) secondVisits = first->visits;
            first = &edge;
        } else if (edge.visits > secondVisits) {
            secondVisits = edge.visits;
        }
    }
    if (first == nullptr || first->visits == 0) return false;

    const float firstQ = first->valueSum / first->visits;
    if (firstQ <= -0.6f) return false;  // don't give up early when losing
    const int minVisits = std::max(32, first->visits / 10);
    for (int i = 0; i < root_->edgeCount; ++i) {
        const Edge& edge = root_->edges[i];
        if (&edge == first || edge.proof == Proof::Loss || edge.visits < minVisits) continue;
        if (edge.valueSum / edge.visits > firstQ) return false;
    }
    return static_cast<double>(first->visits - secondVisits) > remaining;
}

bool Search::simulate(const Board& root, NodeList& nodes, std::vector<Step>& path, Rng& rng,
                      std::array<Colour, kCells>& filled) {
    Board board = root;
    path.clear();
    Node* node = root_;

    // Go down the tree to a new position. Every node in the tree has no winning
    // move, so the moves on the way never end the game.
    while (true) {
        Edge* edge;
        Node* child;
        Proof proof;
        bool expandHere = false, firstVisit = false;
        int visits = 0;  // of the move into the next position
        {
            std::lock_guard<SpinLock> guard(node->lock);
            edge = selectEdge(*node);
            if (edge == nullptr) {
                // Every move here loses, which another thread has just found.
                // So the move into this node wins.
                if (path.empty()) return false;
                break;
            }
            child = edge->child;
            proof = edge->proof;
            visits = edge->visits;
            if (child == nullptr && proof == Proof::None) {
                if (edge->expanding) {
                    removeVirtualLosses(path);
                    return false;
                }
                // With playouts, a position needs a few visits before it gets a node
                expandHere = playouts_ == nullptr || edge->visits + 1 >= config_.expandAfter;
                edge->expanding = expandHere;
                firstVisit = edge->visits == 0;
            }
            ++edge->virtualLosses;
        }
        path.push_back({node, edge});

        if (proof != Proof::None) break;  // backUp() uses the proof
        board.play(edge->cell);
        if (child != nullptr) {
            // A position visited often enough gets H-search, once
            if (config_.connections && visits >= config_.knowledgeAfter &&
                !child->knowledge.exchange(true)) {
                const Proof decided = addKnowledge(board, *child);
                if (decided != Proof::None) {
                    propagateProof(path, decided);
                    backUp(path, decided == Proof::Win ? 1.0f : -1.0f);
                    return true;
                }
            }
            node = child;
            continue;
        }

        // A new position: this thread scores it, and expands it if it is time.
        // Whether it is decided never changes, so that is checked only on the
        // first visit and when it gets a node. All of it looks at the position
        // with its inferior cells filled in, which has the same winner.
        const Board view = reduce(board);
        if (firstVisit || expandHere) {
            Proof decided = Proof::None;  // for the move into this position
            if (view.findWinningMove() >= 0) {
                decided = Proof::Loss;
            } else if (config_.connections || config_.inferior) {  // inferior: fill-in can finish a chain
                if (hasVirtualConnection(view, opposite(view.toMove()))) {
                    decided = Proof::Win;
                } else if (hasVirtualConnection(view, view.toMove())) {
                    decided = Proof::Loss;
                }
            }
            if (decided != Proof::None) {
                {
                    std::lock_guard<SpinLock> guard(node->lock);
                    edge->expanding = false;
                }
                propagateProof(path, decided);
                backUp(path, decided == Proof::Win ? 1.0f : -1.0f);
                return true;
            }
        }
        std::bitset<kCells> moves;
        if (expandHere) {
            moves = movesToSearch(view);
            if (moves.none()) {
                // The side to move cannot stop every threat, so the move into this position wins
                {
                    std::lock_guard<SpinLock> guard(node->lock);
                    edge->expanding = false;
                }
                propagateProof(path, Proof::Win);
                backUp(path, 1.0f);
                return true;
            }
        }
        if (playouts_ != nullptr) {
            if (expandHere) {
                float unused;
                std::unique_ptr<Node> added = expand(view, unused, moves);
                {
                    std::lock_guard<SpinLock> guard(node->lock);
                    edge->child = added.get();
                    edge->expanding = false;
                }
                nodes.push_back(std::move(added));
            }
            const float value = playouts_->playout(view, rng, filled);
            backUp(path, -value, &filled);
            return true;
        }
        float value;
        std::unique_ptr<Node> added = expand(view, value, moves);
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

void Search::backUp(const std::vector<Step>& path, float value,
                    const std::array<Colour, kCells>* filled) const {
    // `value` is for the player who made the last move on the path. What is
    // good for one player is bad for the other.
    const bool rave = filled != nullptr && playouts_->options().rave;
    for (std::size_t depth = path.size(); depth-- > 0;) {
        const Step& step = path[depth];
        std::lock_guard<SpinLock> guard(step.node->lock);
        Edge& edge = *step.edge;
        if (edge.proof != Proof::None) value = edge.proof == Proof::Win ? 1.0f : -1.0f;
        edge.virtualLosses -= 1;
        edge.visits += 1;
        edge.valueSum += value;
        if (rave) {
            // Every move at this node whose cell its player took later in
            // the simulation shares the result
            const Colour mover = depth % 2 == 0 ? rootToMove_ : opposite(rootToMove_);
            for (int i = 0; i < step.node->edgeCount; ++i) {
                Edge& other = step.node->edges[i];
                if ((*filled)[other.cell] == mover) {
                    other.raveVisits += 1;
                    other.raveSum += value;
                }
            }
        }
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
        float q = n > 0 ? (edge.valueSum - edge.virtualLosses) / n : unvisitedValue;
        if (edge.raveVisits > 0) {
            // Mostly RAVE at first, then mostly the move's own results
            const float r = static_cast<float>(edge.raveVisits);
            const float beta = r / (r + n + r * n / config_.raveEquivalence);
            q = (1.0f - beta) * q + beta * edge.raveSum / r;
        }
        const float score = q + explore * edge.prior / (1 + n);
        if (score > bestScore) {
            bestScore = score;
            best = &edge;
        }
    }
    return best;
}

}  // namespace hex
