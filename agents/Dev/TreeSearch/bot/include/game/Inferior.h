#pragma once

#include <bitset>

#include "game/Board.h"

namespace hex {

// Inferior cell analysis: empty cells that need not be searched.
//
// A cell is dead if its colour can never change who wins. This is checked
// from its six neighbours (an edge counts as a stone of the side it belongs
// to): for each colour, any path through the cell that colour could use must
// be able to go round it instead, through neighbours that are next to each
// other or joined by that colour's stones.
//
// Two next-to-each-other empty cells are captured by a colour if, whichever
// of them the opponent takes, the colour can take the other and leave the
// opponent's stone dead. The colour can then be given both.
//
// Filling dead cells (with either colour) and captured cells (with the
// colour that captured them) never changes who wins, and a move into any of
// them is never the only winning move. Checks repeat until nothing changes,
// since each stone filled can make more cells dead or captured.
struct InferiorResult {
    Board filled;                 // the board with those cells filled in; the same side to move
    std::bitset<kCells> moves;    // the empty cells left: the moves worth searching
};

InferiorResult inferiorCells(const Board& board);

}  // namespace hex
