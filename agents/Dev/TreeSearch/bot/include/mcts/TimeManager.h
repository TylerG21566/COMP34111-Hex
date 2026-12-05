#pragma once

#include <chrono>

namespace hex {

struct TimeConfig {
    double matchLimitSeconds = 300.0;
    double safetyReserveSeconds = 15.0;
    double targetGameSeconds = 22.0;  // speed is 25% of the mark, don't burn the 5m clock
    double unstableFactor = 1.6;
};

struct MoveBudget {
    std::chrono::milliseconds timeLimit{1000};
    std::chrono::milliseconds maxTimeLimit{1000};
};

class TimeManager {
public:
    explicit TimeManager(TimeConfig config = {});

    void reset();
    MoveBudget allocate(int turn);
    void record(std::chrono::milliseconds elapsed);

    double matchRemainingSeconds() const { return matchRemaining_; }
    double budgetRemainingSeconds() const { return budgetRemaining_; }

private:
    TimeConfig config_;
    double matchRemaining_ = 0.0;
    double budgetRemaining_ = 0.0;
    int lastTurn_ = 0;
};

}  // namespace hex
