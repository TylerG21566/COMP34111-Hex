#include "evaluation/AotiEvaluator.h"

#include <filesystem>
#include <stdexcept>

#include "evaluation/NetworkEvaluator.h"
#include "evaluation/PlayoutEvaluator.h"
#include "evaluation/UniformEvaluator.h"

#ifdef HEX_WITH_AOTI
#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <c10/core/InferenceMode.h>
#include <torch/csrc/inductor/aoti_package/model_package_loader.h>

#include "evaluation/Encoding.h"
#endif

namespace hex {

#ifdef HEX_WITH_AOTI

struct AotiEvaluator::Model {
    Model(const std::string& folder, int threads)
        : loader(folder, "model", /*run_single_threaded=*/false,
                 static_cast<std::size_t>(threads)) {}
    // Holds `threads` copies of the network, so that each thread can run one
    torch::inductor::AOTIModelPackageLoader loader;
};

AotiEvaluator::AotiEvaluator(const std::string& folder, int threads) {
    // Each search thread runs its own evaluations, so LibTorch must not start
    // threads of its own: they would compete for the 8 CPUs, and could use CPU
    // time while the bot is paused. DevAgent.py also sets OMP_NUM_THREADS=1.
    at::set_num_threads(1);
    try {
        model_ = std::make_unique<Model>(folder, threads);
    } catch (const std::exception& e) {
        throw std::runtime_error("cannot load the AOTInductor network in " + folder + ": " +
                                 e.what());
    }
}

AotiEvaluator::~AotiEvaluator() = default;

Evaluation AotiEvaluator::evaluate(const Board& board) const {
    c10::InferenceMode inference;
    at::Tensor input = at::empty({1, Network::kInputs}, at::kFloat);
    encodeBoard(board, input.data_ptr<float>());

    const std::vector<at::Tensor> outputs = model_->loader.run({input});
    if (outputs.size() != 2 || outputs[0].numel() != 1 || outputs[1].numel() != kCells) {
        throw std::runtime_error("the AOTInductor network gave outputs of the wrong size");
    }
    at::Tensor logits = outputs[1].contiguous().to(at::kFloat).clone();
    float* policy = logits.data_ptr<float>();
    softmax(policy, kCells);

    Evaluation result;
    result.value = outputs[0].item<float>();
    result.policy = boardPolicy(policy, board.toMove());
    return result;
}

#else

struct AotiEvaluator::Model {};

AotiEvaluator::AotiEvaluator(const std::string& folder, int) {
    throw std::runtime_error("cannot load " + folder +
                             ": this bot was built without AOTInductor (build with HEX_AOTI=1)");
}

AotiEvaluator::~AotiEvaluator() = default;

Evaluation AotiEvaluator::evaluate(const Board&) const { return {}; }

#endif

std::unique_ptr<Evaluator> loadEvaluator(const std::string& path, int threads) {
    if (path == "uniform") return std::make_unique<UniformEvaluator>();
    if (path.rfind("playout", 0) == 0) {
        // "playout", or e.g. "playout-norave-nobridges" to turn parts off
        PlayoutOptions options;
        options.bridges = path.find("-nobridges") == std::string::npos;
        options.rave = path.find("-norave") == std::string::npos;
        options.priors = path.find("-nopriors") == std::string::npos;
        return std::make_unique<PlayoutEvaluator>(options);
    }
    if (std::filesystem::is_directory(path)) return std::make_unique<AotiEvaluator>(path, threads);
    return std::make_unique<NetworkEvaluator>(Network::load(path));
}

}  // namespace hex
