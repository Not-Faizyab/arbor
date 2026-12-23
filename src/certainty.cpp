#include "certainty.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>

namespace certainty {
namespace {
Network net;
bool loaded = false;
typedef float V __attribute__((vector_size(64), may_alias));

// A cheap stand-in for tanh.
float bend(float x) { return x / (1 + std::fabs(x)); }
}  // namespace

void describe(const Question& q, const float* summary, float* out) {
    const float d = float(q.depth), lead = float(q.lead);
    const bool hash = q.hash_bound != 0;
    const float x[SCALARS] = {
        1.0f, d / 8, std::log2(d + 1) / 3, bend(lead / 50), bend(lead / 150), bend(lead / 450), bend(lead / (20 + float(q.doubt))), bend(lead / (40 * d + 20)),
        float(q.improving), float(q.opponent_worsening), float(q.cut), float(q.after_null), float(q.hash_move), float(hash),
        hash ? bend(float(q.hash_lead) / 60) : 0, hash ? bend(float(q.hash_lead) / 250) : 0, hash ? std::clamp(float(q.hash_depth - q.depth) / 8, -1.0f, 1.0f) : 0,
        float(q.hash_bound == 2), float(q.hash_bound == 1), float(q.doubt) / 200, bend(float(q.bar) / 300), float(q.pieces) / 8, float(q.rule50) / 100,
        float(q.attacked) / 4, float(q.attacked_by_pawns) / 2,
    };
    std::memcpy(out, x, sizeof x);
    std::memcpy(out + SCALARS, summary, nnue::SUMMARY * sizeof(float));
    std::fill(out + SCALARS + nnue::SUMMARY, out + INPUTS, 0.0f);
}

float log_odds(const Network& n, const float* in) {
    V h1[H1 / 16], h2;
    std::memcpy(h1, n.b1, sizeof h1);
    for (int i = 0; i < SCALARS + nnue::SUMMARY; i++) {
        const V* w = (const V*)n.w1[i];
        for (int k = 0; k < H1 / 16; k++) h1[k] += in[i] * w[k];
    }
    std::memcpy(&h2, n.b2, sizeof h2);
    const float* a = (const float*)h1;
    for (int i = 0; i < H1; i++) if (a[i] > 0) h2 += a[i] * *(const V*)n.w2[i];
    const V zero = {};
    h2 = h2 > zero ? h2 : zero;
    h2 *= *(const V*)n.w3;
    for (int k = 8; k; k /= 2) for (int i = 0; i < k; i++) h2[i] += h2[i + k];
    return h2[0] + n.b3;
}

bool available() { return loaded; }
const Network& network() { return net; }

bool load(const std::string& path) {
    loaded = false;
    if (path.empty() || path == "none") return true;
    std::ifstream in(path, std::ios::binary);
    u32 magic = 0;
    in.read((char*)&magic, sizeof magic);
    in.read((char*)&net, sizeof net);
    return loaded = in && magic == MAGIC;
}

}  // namespace certainty
