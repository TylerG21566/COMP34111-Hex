#pragma once

#include <memory>
#include <string>

#include "evaluation/Evaluator.h"

namespace hex {

// Scores positions with a network compiled by PyTorch's AOTInductor
// (EvalNetwork/training/aoti_export.py), run through LibTorch from the PyTorch
// that is installed in the marking image. An alternative to NetworkEvaluator,
// which runs the network with our own code.
//
// Only built with HEX_AOTI=1 (see build.sh), because it needs LibTorch. This
// header does not include LibTorch, so other files can include it either way.
class AotiEvaluator : public Evaluator {
public:
    // `folder` is written by aoti_export.py. Up to `threads` threads may
    // evaluate at once. Throws std::runtime_error if the folder cannot be loaded.
    AotiEvaluator(const std::string& folder, int threads);
    ~AotiEvaluator() override;
    Evaluation evaluate(const Board& board) const override;

private:
    struct Model;
    std::unique_ptr<Model> model_;
};

// The evaluator for `path`: "uniform", "playout" (PlayoutEvaluator; add
// -nobridges, -norave or -nopriors to turn parts off), a folder from
// aoti_export.py run with AotiEvaluator (only in builds with HEX_AOTI=1), or a
// weights file from export.py run with NetworkEvaluator. Throws
// std::runtime_error if it cannot be loaded.
std::unique_ptr<Evaluator> loadEvaluator(const std::string& path, int threads);

}  // namespace hex
