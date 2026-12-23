// Chess as a field: an engine with no search tree, no alpha-beta, no neural network and no trained numbers.
//
// The tree of possible games grows exponentially. This borrows the way physics escapes the same problem with many
// interacting particles: let each one move in the average field of all the others, and solve until the picture is
// consistent with itself (mean-field theory, as in Hartree's treatment of atoms).
//
//   - Every piece is a cloud: the probability of standing on each square at each moment of the next few moves.
//   - Every piece has a worth on each square at each moment: what it is, plus what it can still win, minus the danger
//     it is in there. Worths are worked out backwards in time, clouds forwards.
//   - Only one piece moves each turn. That is expressed as a price for a tempo: pieces move only when moving gains
//     more than the price, and the price settles where just about one of them does. Two threats at once overload the
//     price, which is all a fork is.
//   - Danger is not averaged: if a piece were on a square, would an enemy piece gain by taking it there, counting what
//     may then happen to the taker? This pair reaction is what plain averaging would lose.
//
// The work grows in proportion to how far ahead it looks, not exponentially. A move is chosen by making each legal
// move, letting the field settle, and comparing the worth of the two armies.
#pragma once
#include <vector>

#include "../src/position.h"

namespace field {

struct Settings {
    int horizon = 10;     // plies ahead
    int rounds = 14;      // times the field is re-solved
    float heat = 0.25f;   // how sharply a better option is preferred, in pawns
    float damping = 0.5f;
    float share = 1;      // 1: judge by what is left at the end of the flow; 0: by adding up every piece's hopes
    float king = 10;      // what threatening the king is worth, in pawns
};

struct Settled {
    float balance = 0;          // worth of the side to move's army minus the other's, in pawns
    float tempo = 0;            // price of a tempo now
    float change = 0;           // how much the last round still changed it
};

Settled settle(const Position& pos, const Settings& s);

struct Choice { Move move{}; float balance = 0; };
// Every legal move with the balance it leads to, best first.
std::vector<Choice> consider(const Position& pos, const std::vector<u64>& history, const Settings& s, int threads);

}  // namespace field
