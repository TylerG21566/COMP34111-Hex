#include "evaluation/Network.h"

#include "evaluation/Encoding.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <utility>

namespace hex {

namespace {

// The file format, shared with export.py
constexpr char kMagic[] = {'H', 'E', 'X', 'N'};
// Version 2 added the third input plane, Conv2d and Residual
constexpr std::uint32_t kVersion = 2;
enum LayerType : std::uint32_t { kLinear = 1, kRelu = 2, kTanh = 3, kConv2d = 4, kResidual = 5 };
// Limits that keep a damaged file from asking for huge amounts of memory
constexpr std::uint32_t kMaxSize = 1 << 20;
constexpr std::uint32_t kMaxChannels = 1024;
constexpr std::uint32_t kMaxDepth = 16;  // residual blocks inside residual blocks

static_assert(std::endian::native == std::endian::little, "the file is little-endian");

// Reads values from the bytes of a file, and throws if there are too few
class Reader {
public:
    explicit Reader(std::vector<char> bytes) : bytes_(std::move(bytes)) {}

    std::uint32_t readInt() {
        std::uint32_t value;
        copy(&value, sizeof value);
        return value;
    }

    std::vector<float> readFloats(std::uint64_t count) {
        if (count > remaining() / sizeof(float)) throw std::runtime_error("it is too short");
        std::vector<float> values(count);
        copy(values.data(), count * sizeof(float));
        for (float v : values) {
            if (!std::isfinite(v)) throw std::runtime_error("it has weights that are not numbers");
        }
        return values;
    }

    bool startsWith(const char* text, std::size_t size) {
        if (remaining() < size) return false;
        const bool same = std::memcmp(bytes_.data() + position_, text, size) == 0;
        position_ += size;
        return same;
    }

    std::size_t remaining() const { return bytes_.size() - position_; }

private:
    void copy(void* to, std::size_t size) {
        if (size > remaining()) throw std::runtime_error("it is too short");
        std::memcpy(to, bytes_.data() + position_, size);
        position_ += size;
    }

    std::vector<char> bytes_;
    std::size_t position_ = 0;
};

Linear readLinear(Reader& reader) {
    const std::uint32_t inputs = reader.readInt(), outputs = reader.readInt();
    if (inputs == 0 || outputs == 0 || inputs > kMaxSize || outputs > kMaxSize) {
        throw std::runtime_error("it has a layer with an invalid size");
    }

    // PyTorch stores weights as [output][input]
    const std::vector<float> stored = reader.readFloats(std::uint64_t{inputs} * outputs);
    Linear linear;
    linear.inputs = static_cast<int>(inputs);
    linear.outputs = static_cast<int>(outputs);
    linear.weights.resize(stored.size());
    for (std::size_t o = 0; o < outputs; ++o) {
        for (std::size_t i = 0; i < inputs; ++i) {
            linear.weights[i * outputs + o] = stored[o * inputs + i];
        }
    }
    linear.bias = reader.readFloats(outputs);
    return linear;
}

Conv2d readConv2d(Reader& reader) {
    const std::uint32_t in = reader.readInt(), out = reader.readInt(), kernel = reader.readInt();
    if (in == 0 || out == 0 || in > kMaxChannels || out > kMaxChannels || kernel % 2 == 0 ||
        kernel > 2 * kSize - 1) {
        throw std::runtime_error("it has a convolution with an invalid size");
    }
    Conv2d conv;
    conv.inChannels = static_cast<int>(in);
    conv.outChannels = static_cast<int>(out);
    conv.kernel = static_cast<int>(kernel);
    // PyTorch stores weights as [out][in][kernel row][kernel column]
    const std::vector<float> stored = reader.readFloats(std::uint64_t{out} * in * kernel * kernel);
    conv.weights.resize(stored.size());
    const std::size_t taps = std::size_t{kernel} * kernel;
    for (std::size_t o = 0; o < out; ++o) {
        for (std::size_t i = 0; i < in; ++i) {
            for (std::size_t tap = 0; tap < taps; ++tap) {
                conv.weights[(tap * in + i) * out + o] = stored[(o * in + i) * taps + tap];
            }
        }
    }
    conv.bias = reader.readFloats(out);
    return conv;
}

Layers readLayers(Reader& reader, std::uint32_t depth = 0) {
    if (depth > kMaxDepth) throw std::runtime_error("it has residual blocks nested too deeply");
    Layers layers;
    const std::uint32_t count = reader.readInt();
    for (std::uint32_t i = 0; i < count; ++i) {
        switch (reader.readInt()) {
            case kLinear: layers.push_back(readLinear(reader)); break;
            case kConv2d: layers.push_back(readConv2d(reader)); break;
            case kRelu: layers.push_back(Relu{}); break;
            case kTanh: layers.push_back(Tanh{}); break;
            case kResidual: layers.push_back(Residual{readLayers(reader, depth + 1)}); break;
            default: throw std::runtime_error("it has a kind of layer that is not supported");
        }
    }
    return layers;
}

// Checks that each layer fits the one before. Returns the number of outputs.
int checkLayers(const Layers& layers, int size, const std::string& name) {
    auto fail = [&](const std::string& problem) {
        throw std::invalid_argument("the " + name + " has " + problem);
    };
    for (const Layer& layer : layers) {
        if (const Linear* linear = std::get_if<Linear>(&layer)) {
            if (linear->inputs != size) {
                fail("a layer with " + std::to_string(linear->inputs) + " inputs, expected " +
                     std::to_string(size));
            }
            const std::size_t weights = static_cast<std::size_t>(linear->inputs) * linear->outputs;
            if (linear->weights.size() != weights ||
                linear->bias.size() != static_cast<std::size_t>(linear->outputs)) {
                fail("the wrong number of weights");
            }
            size = linear->outputs;
        } else if (const Conv2d* conv = std::get_if<Conv2d>(&layer)) {
            if (conv->inChannels * kCells != size) {
                fail("a convolution with " + std::to_string(conv->inChannels) +
                     " input channels, but " + std::to_string(size) + " inputs (" +
                     std::to_string(kCells) + " per channel)");
            }
            if (conv->kernel <= 0 || conv->kernel % 2 == 0) fail("a convolution with an even kernel");
            const std::size_t weights = static_cast<std::size_t>(conv->outChannels) *
                                        conv->inChannels * conv->kernel * conv->kernel;
            if (conv->weights.size() != weights ||
                conv->bias.size() != static_cast<std::size_t>(conv->outChannels)) {
                fail("the wrong number of weights");
            }
            size = conv->outChannels * kCells;
        } else if (const Residual* residual = std::get_if<Residual>(&layer)) {
            if (checkLayers(residual->body, size, name) != size) {
                fail("a residual block that changes the size");
            }
        }
    }
    return size;
}

std::vector<float> runLayers(const Layers& layers, std::vector<float> values);

std::vector<float> run(const Linear& linear, const std::vector<float>& input) {
    std::vector<float> output = linear.bias;
    const int outputs = linear.outputs;
    float* out = output.data();
    for (int i = 0; i < linear.inputs; ++i) {
        // Most board cells, and many values after a ReLU, are 0
        const float value = input[i];
        if (value == 0.0f) continue;
        const float* weights = linear.weights.data() + static_cast<std::size_t>(i) * outputs;
        for (int o = 0; o < outputs; ++o) out[o] += value * weights[o];
    }
    return output;
}

// How a convolution is split up for speed: kGroup cells next to each other in a
// row are worked out together, kBlock output channels at a time, so that each
// weight read from memory is used kGroup times while the sums stay in registers.
// Vec is 8 floats, handled by one SIMD instruction where the CPU can (AVX2 with
// -march=x86-64-v3; two NEON instructions on ARM). GCC and Clang both support it.
using Vec = float __attribute__((vector_size(32)));
constexpr int kLanes = 8;
constexpr int kGroup = 4;
constexpr int kVecs = 2;
constexpr int kBlock = kVecs * kLanes;  // 16
constexpr int kGroupedColumns = (kSize + kGroup - 1) / kGroup * kGroup;  // 12

Vec load(const float* from) {
    Vec v;
    std::memcpy(&v, from, sizeof v);
    return v;
}

Vec splat(float value) { return Vec{value, value, value, value, value, value, value, value}; }

// Sums of kGroup cells in one row, from `column` on, for the kBlock output
// channels from `first` on. `padded` is the input as [row][column][channel] with
// a border of zeros, so every kernel tap can be read without checking the edges.
void sumBlock(const Conv2d& conv, const float* padded, int width, int row, int column,
              int first, float* sums) {
    const int in = conv.inChannels, out = conv.outChannels, k = conv.kernel;
    Vec sum[kGroup][kVecs];
    for (int v = 0; v < kVecs; ++v) {
        const Vec bias = load(conv.bias.data() + first + v * kLanes);
        for (int g = 0; g < kGroup; ++g) sum[g][v] = bias;
    }
    for (int ky = 0; ky < k; ++ky) {
        for (int kx = 0; kx < k; ++kx) {
            const float* from = padded + static_cast<std::size_t>((row + ky) * width + column + kx) * in;
            const float* tap =
                conv.weights.data() + static_cast<std::size_t>(ky * k + kx) * in * out + first;
            for (int i = 0; i < in; ++i) {
                const float* weights = tap + static_cast<std::size_t>(i) * out;
                Vec w[kVecs];
                for (int v = 0; v < kVecs; ++v) w[v] = load(weights + v * kLanes);
                for (int g = 0; g < kGroup; ++g) {
                    const Vec value = splat(from[g * in + i]);
                    for (int v = 0; v < kVecs; ++v) sum[g][v] += value * w[v];
                }
            }
        }
    }
    // The last group goes past the board's edge: those sums are not kept
    for (int g = 0; g < kGroup && column + g < kSize; ++g) {
        float* to = sums + static_cast<std::size_t>(row * kSize + column + g) * out + first;
        std::memcpy(to, sum[g], sizeof sum[g]);
    }
}

// The same for one cell and the output channels left over after the blocks, of
// which there are fewer than kBlock (for example the 1-channel convolutions in
// the heads). Plain loops: these are a small part of the work.
void sumRest(const Conv2d& conv, const float* padded, int width, int cell, int first,
             float* sums) {
    const int in = conv.inChannels, out = conv.outChannels, k = conv.kernel;
    const int row = cell / kSize, column = cell % kSize;
    float* sum = sums + static_cast<std::size_t>(cell) * out;
    for (int o = first; o < out; ++o) sum[o] = conv.bias[o];
    for (int ky = 0; ky < k; ++ky) {
        for (int kx = 0; kx < k; ++kx) {
            const float* from = padded + static_cast<std::size_t>((row + ky) * width + column + kx) * in;
            const float* tap = conv.weights.data() + static_cast<std::size_t>(ky * k + kx) * in * out;
            for (int i = 0; i < in; ++i) {
                const float value = from[i];
                if (value == 0.0f) continue;
                const float* weights = tap + static_cast<std::size_t>(i) * out;
                for (int o = first; o < out; ++o) sum[o] += value * weights[o];
            }
        }
    }
}

// Each output cell adds up, for each kernel tap and each input channel, input
// value * that tap's weights for all output channels.
std::vector<float> run(const Conv2d& conv, const std::vector<float>& input) {
    const int in = conv.inChannels, out = conv.outChannels, reach = conv.kernel / 2;
    const int width = kGroupedColumns + 2 * reach, height = kSize + 2 * reach;

    // Values are passed between layers as [channel][cell], as PyTorch does
    thread_local std::vector<float> padded, sums;
    padded.assign(static_cast<std::size_t>(width) * height * in, 0.0f);
    sums.resize(static_cast<std::size_t>(kCells) * out);
    for (int i = 0; i < in; ++i) {
        for (int cell = 0; cell < kCells; ++cell) {
            const int row = cell / kSize + reach, column = cell % kSize + reach;
            padded[static_cast<std::size_t>(row * width + column) * in + i] =
                input[static_cast<std::size_t>(i) * kCells + cell];
        }
    }

    const int blocked = out - out % kBlock;
    for (int row = 0; row < kSize; ++row) {
        for (int column = 0; column < kSize; column += kGroup) {
            for (int first = 0; first < blocked; first += kBlock) {
                sumBlock(conv, padded.data(), width, row, column, first, sums.data());
            }
        }
    }
    if (blocked < out) {
        for (int cell = 0; cell < kCells; ++cell) {
            sumRest(conv, padded.data(), width, cell, blocked, sums.data());
        }
    }

    std::vector<float> output(static_cast<std::size_t>(out) * kCells);
    for (int cell = 0; cell < kCells; ++cell) {
        for (int o = 0; o < out; ++o) {
            output[static_cast<std::size_t>(o) * kCells + cell] =
                sums[static_cast<std::size_t>(cell) * out + o];
        }
    }
    return output;
}

std::vector<float> run(const Residual& residual, std::vector<float> values) {
    std::vector<float> output = runLayers(residual.body, values);
    for (std::size_t i = 0; i < output.size(); ++i) output[i] += values[i];
    return output;
}

std::vector<float> run(const Relu&, std::vector<float> values) {
    for (float& v : values) v = std::max(v, 0.0f);
    return values;
}

std::vector<float> run(const Tanh&, std::vector<float> values) {
    for (float& v : values) v = std::tanh(v);
    return values;
}

std::vector<float> runLayers(const Layers& layers, std::vector<float> values) {
    for (const Layer& layer : layers) {
        values = std::visit([&](const auto& l) { return run(l, std::move(values)); }, layer);
    }
    return values;
}

}  // namespace

Network::Network(Layers trunk, Layers valueHead, Layers policyHead)
    : trunk_(std::move(trunk)),
      valueHead_(std::move(valueHead)),
      policyHead_(std::move(policyHead)) {
    const int features = checkLayers(trunk_, kInputs, "trunk");
    if (checkLayers(valueHead_, features, "value head") != 1) {
        throw std::invalid_argument("the value head must have 1 output");
    }
    if (valueHead_.empty() || !std::holds_alternative<Tanh>(valueHead_.back())) {
        throw std::invalid_argument("the value head must end in tanh");
    }
    if (checkLayers(policyHead_, features, "policy head") != kCells) {
        throw std::invalid_argument("the policy head must have " + std::to_string(kCells) +
                                    " outputs");
    }
}

Network Network::load(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("cannot open network file " + path);
    Reader reader(std::vector<char>(std::istreambuf_iterator<char>(file), {}));

    try {
        if (!reader.startsWith(kMagic, sizeof kMagic)) {
            throw std::runtime_error("it was not written by export.py");
        }
        if (reader.readInt() != kVersion) {
            throw std::runtime_error("it has a different format version");
        }
        Layers trunk = readLayers(reader);
        Layers valueHead = readLayers(reader);
        Layers policyHead = readLayers(reader);
        if (reader.remaining() != 0) throw std::runtime_error("it has extra data at the end");
        return Network(std::move(trunk), std::move(valueHead), std::move(policyHead));
    } catch (const std::exception& e) {
        throw std::runtime_error("invalid network file " + path + ": " + e.what());
    }
}

Network::Output Network::forward(const std::vector<float>& input) const {
    const std::vector<float> features = runLayers(trunk_, input);

    Output output;
    output.value = runLayers(valueHead_, features)[0];
    output.policy = runLayers(policyHead_, features);

    softmax(output.policy.data(), static_cast<int>(output.policy.size()));
    return output;
}

}  // namespace hex
