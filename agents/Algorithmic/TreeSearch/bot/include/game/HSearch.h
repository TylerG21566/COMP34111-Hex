#pragma once

#include <bitset>

#include "game/Board.h"

namespace hex {

// H-search (Anshelevich): virtual connections for one colour, built up from
// adjacent cells with two rules.
//
// A full connection between two points (an empty cell, a group of the
// colour's stones, or one of its sides) holds whoever moves first; its
// carrier is the set of empty cells it relies on. A semi connection holds if
// the colour moves first, at its key, which is part of its carrier.
//
//   AND: x-z and z-y, with carriers that do not overlap and do not contain
//        x or y, give x-y: full if z is a stone, semi with key z if z is empty.
//   OR:  semi connections x-y whose carriers have no cell in common give a
//        full x-y: whatever the opponent plays, one of them survives.
//
// What it finds is always right; it misses some connections, and keeps only
// a few connections per pair of points so that it stays fast.
struct HSearchResult {
    // The colour is certain to connect its sides, whoever moves next
    bool connected = false;
    std::bitset<kCells> carrier;   // if connected: the empty cells it relies on
    // The cells in every semi connection between the colour's sides: the
    // opponent, to move, must play in them or lose. All the empty cells if
    // there are none; none if the opponent cannot stop them all.
    std::bitset<kCells> mustPlay;
};

HSearchResult hSearch(const Board& board, Colour colour);

}  // namespace hex
