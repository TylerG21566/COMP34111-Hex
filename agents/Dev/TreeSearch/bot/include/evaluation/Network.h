#pragma once

#include <string>
#include <variant>
#include <vector>

#include "game/Board.h"

namespace hex {

// The layers of the network. A new kind of layer needs a struct here, cases in
// Network.cpp (reading, checking and running it), and a case in export.py.
//
// Values pass between layers as one flat list. Convolutions read it as
// channels of kSize x kSize cells, [channel][row][column], which is how PyTorch
// stores them too, so a Linear layer after a convolution needs no Flatten.
struct Linear {
    int inputs = 0;
    int outputs = 0;
    std::vector<float> weights;  // [input * outputs + output]
    std::vector<float> bias;     // [output]
};

// A convolution over the board, with stride 1 and zero padding that keeps the
// board size. Batch norm is folded into it by export.py.
struct Conv2d {
    int inChannels = 0;
    int outChannels = 0;
    int kernel = 0;  // odd
    // [kernel row][kernel column][in][out], so that the innermost loop runs over
    // the output channels. Network::load converts from PyTorch's [out][in][row][column].
    std::vector<float> weights;
    std::vector<float> bias;  // [out]
};

struct Relu {};
struct Tanh {};
struct Residual;

using Layer = std::variant<Linear, Conv2d, Relu, Tanh, Residual>;
using Layers = std::vector<Layer>;

// output = input + body(input), as in a ResNet. The body must keep the size.
struct Residual {
    Layers body;
};

// A neural network whose layers come from a file written by export.py, so a
// different network needs no change here. Only its ends are fixed:
//
//   input (363) -> trunk -> value head  -> value (1), ends in tanh
//                        -> policy head -> one logit per cell (121)
class Network {
public:
    // Three planes of kSize x kSize. Plane 0: the side to move's stones.
    // Plane 1: the opponent's stones. Plane 2: all 1, so that convolutions can
    // tell the board's edges (padded with 0) from empty cells.
    static constexpr int kPlanes = 3;
    static constexpr int kInputs = kPlanes * kCells;

    struct Output {
        float value = 0.0f;         // -1 to 1, for the side to move
        std::vector<float> policy;  // one per cell, softmax, sums to 1
    };

    // Throws std::invalid_argument if the layers do not fit together, or do not
    // have the inputs and outputs above.
    Network(Layers trunk, Layers valueHead, Layers policyHead);

    // Throws std::runtime_error if the file cannot be read or is not valid.
    static Network load(const std::string& path);

    // `input` must have kInputs values.
    Output forward(const std::vector<float>& input) const;

private:
    Layers trunk_;
    Layers valueHead_;
    Layers policyHead_;
};

}  // namespace hex
