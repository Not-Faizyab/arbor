// Predicts the answer to the question a search is about to ask.
//
// Almost every position in the tree is searched only to learn whether its value reaches a bar (beta). This predicts
// that answer beforehand, as a probability, from what is already known: the evaluation's distance from the bar, its
// likely error, earlier shallower results and the evaluation network's own last layers. It is trained on the outcomes
// of Arbor's own searches.
#pragma once
#include <string>

#include "nnue.h"

namespace certainty {

constexpr int SCALARS = 25, INPUTS = SCALARS + nnue::SUMMARY + 7;  // padded to a multiple of 16
constexpr int H1 = 32, H2 = 16;
static_assert(INPUTS % 16 == 0);
constexpr u32 MAGIC = 0x31545243;  // "CRT1"

struct Network {
    alignas(64) float w1[INPUTS][H1], b1[H1];
    alignas(64) float w2[H1][H2], b2[H2];
    alignas(64) float w3[H2];
    float b3;
};

struct Question {
    int depth = 0;
    int lead = 0;     // best estimate of the value minus the bar, centipawns
    int bar = 0;
    int doubt = 0;    // likely error of the static evaluation, centipawns
    bool improving = false, opponent_worsening = false, cut = false, after_null = false, hash_move = false;
    int hash_lead = 0, hash_depth = -1, hash_bound = 0;  // an earlier search's score minus the bar, if any
    int pieces = 0, rule50 = 0, attacked = 0, attacked_by_pawns = 0;
};

void describe(const Question& q, const float* summary, float* out);  // fills INPUTS numbers
float log_odds(const Network& net, const float* in);

bool available();
bool load(const std::string& path);
const Network& network();

// Logarithm of the odds that the search will reach the bar.
inline float ask(const Question& q, const float* summary) {
    alignas(64) float in[INPUTS];
    describe(q, summary, in);
    return log_odds(network(), in);
}

// One recorded search and its outcome.
struct Record {
    float in[INPUTS];
    u8 reached, depth, pruned, pad;  // pruned: what today's rules would have said: 0 nothing, 1 reached, 2 not reached
    float nodes;                       // positions it took
};

}  // namespace certainty
