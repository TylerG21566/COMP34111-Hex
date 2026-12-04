#include "mcts/TimeManager.h"

#include <algorithm>
#include <cmath>

namespace hex {

TimeManager::TimeManager(TimeConfig config) : config_(config) {
    reset();
}

void TimeManager::reset() {
    matchRemaining_ = std::max(0.0, config_.matchLimitSeconds - config_.safetyReserveSeconds);
    budgetRemaining_ = config_.targetGameSeconds;
    lastTurn_ = 0;
}

MoveBudget TimeManager::allocate(int turn) {
    if (turn <= lastTurn_) reset();
    lastTurn_ = turn;

    if (matchRemaining_ <= 0.05) {
        return {std::chrono::milliseconds{20}, std::chrono::milliseconds{20}};
    }

    // Dip into the match clock if a tough game runs past targetGameSeconds
    const double pool = std::min(
        matchRemaining_,
        std::max(budgetRemaining_, std::min(8.0, matchRemaining_ * 0.05)));

    // Peak budget around plies 12-38 where games are usually decided
    constexpr double kDivisor = 6.5;
    constexpr int kPeakEndPly = 42;
    const double movesLeft = std::max(0.0, (kPeakEndPly - turn) / 2.0);
    double base = pool / (kDivisor + movesLeft);

    if (turn <= 4) {
        base *= 0.65;
    } else if (turn <= 8) {
        base *= 0.80;
    } else if (turn >= 50) {
        base *= 0.70;
    }

    base = std::clamp(base, 0.15, 1.50);
    const double hardCap = std::max(0.02, matchRemaining_ * 0.25);
    base = std::min(base, hardCap);
    const double extended = std::min(std::min(base * config_.unstableFactor, 2.40), hardCap);

    auto toMs = [](double seconds) {
        return std::chrono::milliseconds{
            std::max(20, static_cast<int>(std::lround(seconds * 1000.0)))};
    };
    const auto baseMs = toMs(base);
    return {baseMs, std::max(baseMs, toMs(extended))};
}

void TimeManager::record(std::chrono::milliseconds elapsed) {
    const double seconds = std::max(0.0, elapsed.count() / 1000.0);
    matchRemaining_ = std::max(0.0, matchRemaining_ - seconds);
    budgetRemaining_ = std::max(0.0, budgetRemaining_ - seconds);
}

}  // namespace hex
