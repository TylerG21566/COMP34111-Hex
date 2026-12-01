#include "evaluation/NetworkEvaluator.h"

#include <vector>

#include "evaluation/Encoding.h"

namespace hex {

Evaluation NetworkEvaluator::evaluate(const Board& board) const {
    std::vector<float> input(Network::kInputs);
    encodeBoard(board, input.data());

    const Network::Output output = network_.forward(input);

    Evaluation result;
    result.value = output.value;
    result.policy = boardPolicy(output.policy.data(), board.toMove());
    return result;
}

}  // namespace hex
