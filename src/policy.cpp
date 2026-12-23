#include "policy.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <memory>
#include <vector>

#ifdef ARBOR_POLICY
#include "embed.h"
__asm__(ARBOR_DATA_SECTION ".balign 64\n.global arbor_policy_data\narbor_policy_data:\n.incbin \"" ARBOR_POLICY "\"\n"
        ".global arbor_policy_end\narbor_policy_end:\n.byte 0\n" ARBOR_CODE_SECTION);
extern "C" const unsigned char arbor_policy_data[], arbor_policy_end[];
#endif

namespace policy {
namespace {

Network net;
bool loaded = false;

struct Header { u32 magic, hidden; u64 fingerprint; };

bool parse(const unsigned char* data, size_t size) {
    Header h;
    if (size != sizeof h + sizeof net) return false;
    std::memcpy(&h, data, sizeof h);
    if (h.magic != MAGIC || h.hidden != u32(nnue::HIDDEN) || h.fingerprint != nnue::fingerprint()) return false;
    std::memcpy(&net, data + sizeof h, sizeof net);
    return true;
}

}  // namespace

bool available() { return loaded; }

void init() {
#ifdef ARBOR_POLICY
    loaded = nnue::available() && parse(arbor_policy_data, size_t(arbor_policy_end - arbor_policy_data));
#endif
}

bool load(const std::string& path) {
    loaded = false;
    if (path.empty() || path == "none") return true;
    std::ifstream in(path, std::ios::binary);
    std::vector<unsigned char> data((std::istreambuf_iterator<char>(in)), {});
    return loaded = nnue::available() && parse(data.data(), data.size());
}

bool save(const Network& from, const std::string& path) {
    std::ofstream out(path, std::ios::binary);
    const Header h{MAGIC, u32(nnue::HIDDEN), nnue::fingerprint()};
    out.write((const char*)&h, sizeof h);
    out.write((const char*)&from, sizeof from);
    return bool(out);
}

int doubt(const Position& pos, const float* summary) {
    const int b = nnue::output_bucket(popcount(pos.occ()));
    float part[8] = {};
    for (int i = 0; i < nnue::SUMMARY; i += 8)
        for (int k = 0; k < 8; k++) part[k] += summary[i + k] * net.doubt[b][i + k];
    const float z = ((part[0] + part[4]) + (part[1] + part[5])) + ((part[2] + part[6]) + (part[3] + part[7])) + net.doubt_bias[b];
    return int(100 * std::exp(std::clamp(z, -4.0f, 2.0f)));
}

void score(const Position& pos, nnue::Accumulator* stack, int ply, nnue::Cache& cache, const MoveList& moves, float* out) {
    typedef float F __attribute__((vector_size(64), may_alias));
    constexpr int W = WIDTH / 16;
    if (!moves.size) return;
    alignas(64) u8 in[2 * nnue::HIDDEN];
    alignas(64) i32 sums[WIDTH];
    alignas(64) float h[WIDTH];
    nnue::activations(pos, stack, ply, cache, in);
    for (int k = 0; k < WIDTH / nnue::L1; k++) nnue::dense_sums(in, net.dense[k], sums + k * nnue::L1);
    for (int i = 0; i < WIDTH; i++) h[i] = float(sums[i]) * (1.0f / (nnue::QACT * nnue::QB)) + net.bias[i];

    const nnue::View view(pos.stm(), pos.king(pos.stm()));
    const F* hv = (const F*)h;
    const Effects effects(pos);
    float top = -1e9f;
    for (int i = 0; i < moves.size; i++) {
        const Move m = moves.moves[i];
        const int t = type_of(pos.moved(m)), a = m.to() ^ view.flip, b = m.from() ^ view.flip;
        const F *x = (const F*)net.to[t][a], *y = (const F*)net.from[t][b];
        F sum = {};
        for (int k = 0; k < W; k++) sum += hv[k] * (x[k] + y[k]);
        // Add up in a fixed order, so that every machine rounds alike.
        for (int n = 8; n; n /= 2) for (int k = 0; k < n; k++) sum[k] += sum[k + n];
        out[i] = sum[0] + net.to_bias[t][a] + net.from_bias[t][b] + net.effect[t][effects.index(m)];
        top = std::max(top, out[i]);
    }
    float total = 0;
    for (int i = 0; i < moves.size; i++) total += std::exp(out[i] - top);
    const float shift = top + std::log(total / float(moves.size));
    for (int i = 0; i < moves.size; i++) out[i] -= shift;
}

}  // namespace policy
