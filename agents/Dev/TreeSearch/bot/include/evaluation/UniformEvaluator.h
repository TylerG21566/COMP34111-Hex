#pragma once
#include "evaluation/Evaluator.h"

namespace hex {

// Value 0 and equal priors: search guided only by the solver. Used to play the
// first self-play games before any network has been trained, because random
// weights give biased values, not neutral ones.
class UniformEvaluator : public Evaluator {
public:
    Evaluation evaluate(const Board&) const override {
        Evaluation evaluation;            // value 0
        evaluation.policy.fill(1.0f);     // Search drops occupied cells and normalises
        return evaluation;
    }
};

}  // namespace hex