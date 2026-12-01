#pragma once

#include <utility>

#include "evaluation/Evaluator.h"
#include "evaluation/Network.h"

namespace hex {

// Scores positions with a neural network, run by our own code (Network.cpp).
// The board is encoded as Encoding.h describes.
class NetworkEvaluator : public Evaluator {
public:
    explicit NetworkEvaluator(Network network) : network_(std::move(network)) {}
    Evaluation evaluate(const Board& board) const override;

private:
    Network network_;
};

}  // namespace hex
