// Used by EvalNetwork/training/test_match.py: print_evaluation <network>
// Reads one board per line, and prints its value and the policy of each cell.
// The network is a weights file, or a folder from aoti_export.py (only when
// built with HEX_AOTI's flags, as test_match.py --aoti does).

#include <exception>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>

#include "evaluation/AotiEvaluator.h"

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "usage: print_evaluation <network>\n";
        return 2;
    }
    try {
        const std::unique_ptr<hex::Evaluator> evaluator = hex::loadEvaluator(argv[1], 1);
        std::cout << std::setprecision(9);
        std::string line;
        while (std::getline(std::cin, line)) {
            const hex::Evaluation result = evaluator->evaluate(hex::Board::fromProtocol(line));
            std::cout << result.value;
            for (float p : result.policy) std::cout << ' ' << p;
            std::cout << '\n';
        }
    } catch (const std::exception& e) {
        std::cerr << "print_evaluation: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
