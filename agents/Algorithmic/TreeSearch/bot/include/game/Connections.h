#pragma once

#include <bitset>

#include "game/Board.h"

namespace hex {

// Whether `colour` is certain to connect its two sides, whoever moves next.
//
// Its groups of stones are joined by links that the opponent cannot cut in
// one move: two groups with two empty cells next to both (a bridge, or any
// two shared cells), and a group with two empty cells on its own side's
// first row (an edge template). If a chain of such links joins the two sides,
// and no two links use the same empty cell, then each opponent move into a
// link can be answered by taking the link's other cell, so the chain holds.
//
// Never wrong when it says true; it can miss connections (larger templates,
// or chains that need a cleverer choice of cells). If `carrier` is given and
// there is a connection, it is set to the empty cells the chain relies on.
bool hasVirtualConnection(const Board& board, Colour colour,
                          std::bitset<kCells>* carrier = nullptr);

// The empty cells where the side to move must play to stop the opponent
// connecting. For each cell where an opponent stone would give the opponent a
// virtual connection, the side to move must take that cell or one the
// connection relies on: this keeps the cells common to all such threats. All
// the empty cells if there are no threats; none if the side to move cannot
// stop them all, which means it has lost.
std::bitset<kCells> mustPlay(const Board& board);

// The empty cells where a `colour` stone would connect its sides at once
std::bitset<kCells> winsAtOnce(const Board& board, Colour colour);

}  // namespace hex
