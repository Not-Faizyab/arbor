#include "nnue.h"

#include <algorithm>
#include <bit>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <vector>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

#include "memory.h"

#ifdef ARBOR_NET
#include "embed.h"
__asm__(ARBOR_DATA_SECTION ".balign 64\n.global arbor_net_data\narbor_net_data:\n.incbin \"" ARBOR_NET "\"\n"
        ".global arbor_net_end\narbor_net_end:\n.byte 0\n" ARBOR_CODE_SECTION);
extern "C" const unsigned char arbor_net_data[], arbor_net_end[];
#endif

namespace nnue {
namespace {

const Block<Network> storage = allocate_block<Network>();
Network& net = *storage;
bool loaded = false;

template <class N, class F>
void each_field(N& n, F&& f) {
    f(n.feature, sizeof n.feature);
    f(n.feature_bias, sizeof n.feature_bias);
    f(n.dense1, sizeof n.dense1);
    f(n.bias1, sizeof n.bias1);
    f(n.dense2, sizeof n.dense2);
    f(n.bias2, sizeof n.bias2);
    f(n.dense3, sizeof n.dense3);
    f(n.bias3, sizeof n.bias3);
}

bool parse(Network& to, const unsigned char* data, size_t size) {
    u32 head[3];
    size_t body = 0;
    each_field(to, [&](auto&, size_t n) { body += n; });
    if (size != sizeof head + body) return false;
    std::memcpy(head, data, sizeof head);
    if (head[0] != MAGIC || head[1] != u32(HIDDEN) || head[2] != u32(REGIONS)) return false;
    data += sizeof head;
    each_field(to, [&](auto& field, size_t n) { std::memcpy(&field, data, n); data += n; });
    return true;
}

// Thirty-two 16-bit numbers; the compiler splits it on machines without 512-bit registers.
typedef i16 V __attribute__((vector_size(64), may_alias));
constexpr int WIDTH = HIDDEN / 32, GROUP = WIDTH % 12 ? 4 : 12;
static_assert(WIDTH % GROUP == 0);

const V* row(int index) { return (const V*)net.feature[index]; }

// to = from + sum of rows in add - sum of rows in sub, keeping running sums in registers.
void combine(const V* from, V* to, const V* const* add, int adds, const V* const* sub, int subs) {
    for (int at = 0; at < WIDTH; at += GROUP) {
        V acc[GROUP];
        for (int j = 0; j < GROUP; j++) acc[j] = from[at + j];
        for (int i = 0; i < adds; i++) for (int j = 0; j < GROUP; j++) acc[j] += add[i][at + j];
        for (int i = 0; i < subs; i++) for (int j = 0; j < GROUP; j++) acc[j] -= sub[i][at + j];
        for (int j = 0; j < GROUP; j++) to[at + j] = acc[j];
    }
}

// The commonest cases, with the number of rows known in advance.
template <int A, int S>
void combine_fixed(const V* from, V* to, const V* const* add, const V* const* sub) {
    for (int j = 0; j < WIDTH; j++) {
        V x = from[j] + add[0][j] - sub[0][j];
        if constexpr (A > 1) x += add[1][j];
        if constexpr (S > 1) x -= sub[1][j];
        to[j] = x;
    }
}

void refresh(const Position& pos, const View& view, i16* out, Cache::Entry& e) {
    if (!e.filled) {
        std::memcpy(e.v, net.feature_bias, sizeof e.v);
        std::memset(e.pieces, 0, sizeof e.pieces);
        e.filled = true;
    }
    const V *add[32], *sub[32];
    int adds = 0, subs = 0;
    for (Piece pc = 0; pc < 12; pc++) {
        const u64 now = pos.types[type_of(pc)] & pos.colors[color_of(pc)];
        for (u64 b = now & ~e.pieces[pc]; b;) add[adds++] = row(view.index(pc, pop_lsb(b)));
        for (u64 b = e.pieces[pc] & ~now; b;) sub[subs++] = row(view.index(pc, pop_lsb(b)));
        e.pieces[pc] = now;
    }
    combine((const V*)e.v, (V*)e.v, add, adds, sub, subs);
    std::memcpy(out, e.v, sizeof e.v);
}

void apply(const i16* from, i16* to, const Dirty& d, const View& view) {
    if (!d.adds) {
        std::memcpy(to, from, HIDDEN * sizeof(i16));
        return;
    }
    const V *add[2] = {}, *sub[2] = {};
    for (int i = 0; i < d.adds; i++) add[i] = row(view.index(d.add[i].pc, d.add[i].sq));
    for (int i = 0; i < d.subs; i++) sub[i] = row(view.index(d.sub[i].pc, d.sub[i].sq));
    if (d.subs == 1) combine_fixed<1, 1>((const V*)from, (V*)to, add, sub);
    else if (d.adds == 1) combine_fixed<1, 2>((const V*)from, (V*)to, add, sub);
    else combine_fixed<2, 2>((const V*)from, (V*)to, add, sub);
}

// Did this move change the way `side` looks at the board?
bool view_changed(const Dirty& d, Color side) {
    return d.king_from != NO_SQ && d.king_color == side && !(View(side, d.king_from) == View(side, d.king_to));
}

// clamp(v, 0, QA)^2, rescaled to 0..QACT.
void squash(const i16* v, u8* out) {
#if defined(__AVX512BW__)
    const __m512i zero = _mm512_setzero_si512(), top = _mm512_set1_epi16(QA), half = _mm512_set1_epi16(256);
    for (int i = 0; i < HIDDEN; i += 32) {
        __m512i c = _mm512_min_epi16(_mm512_max_epi16(_mm512_load_si512(v + i), zero), top);
        c = _mm512_srli_epi16(_mm512_add_epi16(_mm512_mullo_epi16(c, c), half), 9);
        _mm256_store_si256((__m256i*)(out + i), _mm512_cvtepi16_epi8(c));
    }
#else
    for (int i = 0; i < HIDDEN; i++) {
        const u32 c = u32(std::clamp<int>(v[i], 0, QA));
        out[i] = u8((c * c + 256) >> 9);
    }
#endif
}

}  // namespace

// The first small layer: 2 * HIDDEN bytes in, L1 sums out. Groups of four zero inputs are skipped.
void dense_sums(const u8* in, const i8 (*w)[L1 * 4], i32* out) {
    const i32* groups = (const i32*)in;
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    static_assert(L1 == 16);
    // List the live groups first. Then keep eight running sums, because each addition takes several cycles to
    // finish and a single chain of them would mostly wait.
    alignas(64) u16 live[2 * HIDDEN / 4 + 32];
    int n = 0;
    const __m512i step = _mm512_set1_epi16(32);
    __m512i ids = _mm512_set_epi16(31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17, 16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
    for (int g = 0; g < 2 * HIDDEN / 4; g += 32) {
        const __m512i x = _mm512_load_si512(groups + g), y = _mm512_load_si512(groups + g + 16);
        const u32 mask = u32(_mm512_test_epi32_mask(x, x)) | u32(_mm512_test_epi32_mask(y, y)) << 16;
#if defined(__AVX512VBMI2__)
        _mm512_storeu_si512(live + n, _mm512_maskz_compress_epi16(mask, ids));
        n += std::popcount(mask);
#else
        for (u32 m = mask; m; m &= m - 1) live[n++] = u16(g + std::countr_zero(m));
#endif
        ids = _mm512_add_epi16(ids, step);
    }
    __m512i sum[8];
    for (auto& x : sum) x = _mm512_setzero_si512();
    int i = 0;
    for (; i + 8 <= n; i += 8)
        for (int k = 0; k < 8; k++) sum[k] = _mm512_dpbusd_epi32(sum[k], _mm512_set1_epi32(groups[live[i + k]]), _mm512_load_si512(w[live[i + k]]));
    for (; i < n; i++) sum[i & 7] = _mm512_dpbusd_epi32(sum[i & 7], _mm512_set1_epi32(groups[live[i]]), _mm512_load_si512(w[live[i]]));
    for (int k = 0; k < 4; k++) sum[k] = _mm512_add_epi32(sum[k], sum[k + 4]);
    _mm512_store_si512(out, _mm512_add_epi32(_mm512_add_epi32(sum[0], sum[1]), _mm512_add_epi32(sum[2], sum[3])));
#elif defined(__AVX2__)
    const __m256i ones = _mm256_set1_epi16(1);
    __m256i lo = _mm256_setzero_si256(), hi = lo;
    for (int g = 0; g < 2 * HIDDEN / 4; g++) {
        if (!groups[g]) continue;
        const __m256i x = _mm256_set1_epi32(groups[g]);
        // Two products of at most 127 * 127 each cannot overflow 16 bits.
        lo = _mm256_add_epi32(lo, _mm256_madd_epi16(_mm256_maddubs_epi16(x, _mm256_load_si256((const __m256i*)w[g])), ones));
        hi = _mm256_add_epi32(hi, _mm256_madd_epi16(_mm256_maddubs_epi16(x, _mm256_load_si256((const __m256i*)(w[g] + 32))), ones));
    }
    _mm256_store_si256((__m256i*)out, lo);
    _mm256_store_si256((__m256i*)(out + 8), hi);
#else
    std::memset(out, 0, L1 * sizeof(i32));
    for (int g = 0; g < 2 * HIDDEN / 4; g++) {
        if (!groups[g]) continue;
        for (int k = 0; k < L1; k++)
            for (int i = 0; i < 4; i++) out[k] += in[g * 4 + i] * w[g][k * 4 + i];
    }
#endif
}

bool available() { return loaded; }

void init() {
#ifdef ARBOR_NET
    loaded = parse(net, arbor_net_data, size_t(arbor_net_end - arbor_net_data));
    if (!loaded) std::fputs("info string the built-in network does not fit this build; using the hand-written evaluation\n", stdout);
#endif
}

bool read(Network& to, const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    std::vector<unsigned char> data((std::istreambuf_iterator<char>(in)), {});
    return parse(to, data.data(), data.size());
}

bool save(const Network& from, const std::string& path) {
    const std::string partial = path + ".tmp";
    {
        std::ofstream out(partial, std::ios::binary);
        u32 head[3] = {MAGIC, u32(HIDDEN), u32(REGIONS)};
        out.write((const char*)head, sizeof head);
        each_field(from, [&](auto& field, size_t n) { out.write((const char*)&field, std::streamsize(n)); });
        if (!out) return false;
    }
    return std::rename(partial.c_str(), path.c_str()) == 0;
}

bool load(const std::string& path) {
    if (path.empty() || path == "hand") {
        loaded = false;
        return true;
    }
    auto fresh = std::make_unique<Network>();
    if (!read(*fresh, path)) return false;
    net = *fresh;
    loaded = true;
    return true;
}

static void update(const Position& pos, Accumulator* stack, int ply, Cache& cache) {
    for (Color side : {WHITE, BLACK}) {
        const View view(side, pos.king(side));
        int i = ply;
        while (i > 0 && !stack[i].ready[side] && !view_changed(stack[i].dirty, side)) i--;
        if (!stack[i].ready[side]) {
            refresh(pos, view, stack[ply].v[side], cache.entry[side][view.slot()]);
        } else {
            for (; i < ply; i++) {
                apply(stack[i].v[side], stack[i + 1].v[side], stack[i + 1].dirty, view);
                stack[i + 1].ready[side] = true;
            }
        }
        stack[ply].ready[side] = true;
    }
}

void activations(const Position& pos, Accumulator* stack, int ply, Cache& cache, u8* out) {
    update(pos, stack, ply, cache);
    squash(stack[ply].v[pos.stm()], out);
    squash(stack[ply].v[~pos.stm()], out + HIDDEN);
}

u64 fingerprint() {
    u64 h = 0;
    const u64* w = (const u64*)&net;
    for (size_t i = 0; i < sizeof net / 8; i++) h = (h ^ w[i]) * 0x100000001B3ull;
    return h;
}

int evaluate(const Position& pos, Accumulator* stack, int ply, Cache& cache, float* summary) {
    const int b = output_bucket(popcount(pos.occ()));
    alignas(64) u8 in[2 * HIDDEN];
    alignas(64) i32 sums[L1];
    alignas(64) float z1[L1], a1[2 * L1], z2[L2];
    activations(pos, stack, ply, cache, in);
    dense_sums(in, net.dense1[b], sums);
    for (int i = 0; i < L1; i++) z1[i] = float(sums[i]) * (1.0f / (QACT * QB)) + net.bias1[b][i];
    for (int i = 0; i < L1; i++) {
        a1[i] = std::min(std::max(z1[i], 0.0f), 1.0f);
        a1[L1 + i] = std::min(z1[i] * z1[i], 1.0f);
    }
    typedef float F __attribute__((vector_size(64), may_alias));
    F sum2[L2 / 16];
    std::memcpy(sum2, net.bias2[b], sizeof sum2);
    for (int i = 0; i < 2 * L1; i++)
        for (int k = 0; k < L2 / 16; k++) sum2[k] += a1[i] * ((const F*)net.dense2[b][i])[k];
    std::memcpy(z2, sum2, sizeof z2);
    if (summary) std::memcpy(summary, a1, sizeof a1);
    // Eight running sums in a fixed order, so that every machine rounds alike.
    float part[8] = {};
    for (int k = 0; k < L2; k += 8)
        for (int i = 0; i < 8; i++) {
            const float c = std::min(std::max(z2[k + i], 0.0f), 1.0f);
            part[i] += c * c * net.dense3[b][k + i];
            if (summary) summary[2 * L1 + k + i] = c * c;
        }
    const float deep = ((part[0] + part[4]) + (part[1] + part[5])) + ((part[2] + part[6]) + (part[3] + part[7]));
    return int((z1[0] + deep + net.bias3[b]) * SCALE);
}

}  // namespace nnue
