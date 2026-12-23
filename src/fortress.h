// Proves that a side can hold a draw for ever, by finding a closed set of positions.
//
// Ordinary search looks a fixed distance ahead, so it can never see that nothing will ever happen.
// This looks for a set S of positions, containing the current one, such that
//   - when the attacker is to move, every legal move leads to a position in S;
//   - when the defender is to move, at least one legal move does;
//   - the defender is not checkmated anywhere in S.
// If S exists, the defender can stay inside it for ever and cannot lose. No evaluation is involved.
#pragma once
#include <string>
#include <vector>

#include "position.h"

struct Certificate {
    struct Entry { Position pos; Move reply; };  // reply: the defender's move, or none when the attacker is to move
    std::vector<Entry> entries;                  // the first is the position asked about
};

struct ProofResult {
    enum Verdict { PROVEN, FAILED, OUT_OF_BUDGET } verdict = OUT_OF_BUDGET;
    size_t explored = 0;     // positions looked at
    size_t closed_size = 0;  // positions in the final set
};

struct ProofLimits {
    size_t max_positions = 1000000;
    // Give up on lines where the defender ends up this much further behind than at the start, in pawns.
    // This can only make a proof harder to find, never wrong.
    int slack = 1;
    // Give up on lines with more captures than this. Again, harder to find but never wrong.
    int max_captures = 32;
};

ProofResult prove_hold(const Position& root, Color defender, const ProofLimits& limits, Certificate* out = nullptr);

// Tries with no captures allowed, then with more and more. `limits.max_positions` applies to each attempt.
ProofResult prove_hold_stepwise(const Position& root, Color defender, ProofLimits limits, Certificate* out = nullptr);

// Checks a certificate from first principles, sharing nothing with the prover but the rules of chess.
bool check_certificate(const Certificate& c, const Position& root, Color defender, std::string* why = nullptr);
