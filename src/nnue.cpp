#include "nnue.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <vector>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

#ifdef ARBOR_NET
__asm__(".section .rodata\n.balign 64\n.global arbor_net_data\narbor_net_data:\n.incbin \"" ARBOR_NET "\"\n"
        ".global arbor_net_end\narbor_net_end:\n.byte 0\n.previous\n");
extern "C" const unsigned char arbor_net_data[], arbor_net_end[];
#endif

namespace nnue {
namespace {

Network net;
bool loaded = false;

template <class N, class F>
void each_field(N& n, F&& f) {
    f(n.feature, sizeof n.feature);
    f(n.feature_bias, sizeof n.feature_bias);
    f(n.output, sizeof n.output);
    f(n.output_bias, sizeof n.output_bias);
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

void refresh(const Position& pos, const View& view, i16* out) {
    i16 acc[HIDDEN];
    std::memcpy(acc, net.feature_bias, sizeof acc);
    for (u64 b = pos.occ(); b;) {
        Square s = pop_lsb(b);
        const i16* w = net.feature[view.index(pos.board[s], s)];
        for (int i = 0; i < HIDDEN; i++) acc[i] += w[i];
    }
    std::memcpy(out, acc, sizeof acc);
}

void apply(const i16* __restrict from, i16* __restrict to, const Dirty& d, const View& view) {
    auto weights = [&](const Dirty::Item& x) { return net.feature[view.index(x.pc, x.sq)]; };
    if (!d.adds) {
        std::memcpy(to, from, HIDDEN * sizeof(i16));
        return;
    }
    const i16 *a0 = weights(d.add[0]), *s0 = weights(d.sub[0]);
    if (d.subs == 1) {
        for (int i = 0; i < HIDDEN; i++) to[i] = i16(from[i] + a0[i] - s0[i]);
    } else if (d.adds == 1) {
        const i16* s1 = weights(d.sub[1]);
        for (int i = 0; i < HIDDEN; i++) to[i] = i16(from[i] + a0[i] - s0[i] - s1[i]);
    } else {
        const i16 *s1 = weights(d.sub[1]), *a1 = weights(d.add[1]);
        for (int i = 0; i < HIDDEN; i++) to[i] = i16(from[i] + a0[i] + a1[i] - s0[i] - s1[i]);
    }
}

// Did this move change the way `side` looks at the board?
bool view_changed(const Dirty& d, Color side) {
    return d.king_from != NO_SQ && d.king_color == side && !(View(side, d.king_from) == View(side, d.king_to));
}

// Sum of clamp(v, 0, QA)^2 * w. Weights are at most 127 in size, so clamp(v) * w fits in 16 bits.
i64 activate(const i16* v, const i16* w) {
#if defined(__AVX512BW__)
    const __m512i zero = _mm512_setzero_si512(), top = _mm512_set1_epi16(QA);
    __m512i sum = zero;
    for (int i = 0; i < HIDDEN; i += 32) {
        __m512i c = _mm512_min_epi16(_mm512_max_epi16(_mm512_load_si512(v + i), zero), top);
        sum = _mm512_add_epi32(sum, _mm512_madd_epi16(_mm512_mullo_epi16(c, _mm512_load_si512(w + i)), c));
    }
    return _mm512_reduce_add_epi64(_mm512_add_epi64(_mm512_cvtepi32_epi64(_mm512_castsi512_si256(sum)), _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(sum, 1))));
#elif defined(__AVX2__)
    const __m256i zero = _mm256_setzero_si256(), top = _mm256_set1_epi16(QA);
    __m256i sum = zero;
    for (int i = 0; i < HIDDEN; i += 16) {
        __m256i c = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256((const __m256i*)(v + i)), zero), top);
        sum = _mm256_add_epi32(sum, _mm256_madd_epi16(_mm256_mullo_epi16(c, _mm256_load_si256((const __m256i*)(w + i))), c));
    }
    const __m256i wide = _mm256_add_epi64(_mm256_cvtepi32_epi64(_mm256_castsi256_si128(sum)), _mm256_cvtepi32_epi64(_mm256_extracti128_si256(sum, 1)));
    const __m128i x = _mm_add_epi64(_mm256_castsi256_si128(wide), _mm256_extracti128_si256(wide, 1));
    return _mm_extract_epi64(x, 0) + _mm_extract_epi64(x, 1);
#else
    i64 sum = 0;
    for (int i = 0; i < HIDDEN; i++) {
        i32 c = std::clamp<i32>(v[i], 0, QA);
        sum += c * w[i] * c;
    }
    return sum;
#endif
}

}  // namespace

bool available() { return loaded; }

void init() {
#ifdef ARBOR_NET
    loaded = parse(net, arbor_net_data, size_t(arbor_net_end - arbor_net_data));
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

int evaluate(const Position& pos, Accumulator* stack, int ply) {
    for (Color side : {WHITE, BLACK}) {
        const View view(side, pos.king(side));
        int i = ply;
        while (i > 0 && !stack[i].ready[side] && !view_changed(stack[i].dirty, side)) i--;
        if (!stack[i].ready[side]) {
            refresh(pos, view, stack[ply].v[side]);
        } else {
            for (; i < ply; i++) {
                apply(stack[i].v[side], stack[i + 1].v[side], stack[i + 1].dirty, view);
                stack[i + 1].ready[side] = true;
            }
        }
        stack[ply].ready[side] = true;
    }
    const int b = output_bucket(popcount(pos.occ()));
    const Color us = pos.stm();
    const i64 sum = activate(stack[ply].v[us], net.output[b]) + activate(stack[ply].v[~us], net.output[b] + HIDDEN);
    return int((sum / QA + net.output_bias[b]) * SCALE / (QA * QB));
}

}  // namespace nnue
