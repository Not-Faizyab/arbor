#include "nnue.h"

#include <algorithm>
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

bool parse(const unsigned char* data, size_t size) {
    constexpr size_t BODY = sizeof net.feature + sizeof net.feature_bias + sizeof net.output + sizeof net.output_bias;
    u32 head[2];
    if (size != sizeof head + BODY) return false;
    std::memcpy(head, data, sizeof head);
    if (head[0] != MAGIC || head[1] != HIDDEN) return false;
    data += sizeof head;
    auto take = [&](auto& field) { std::memcpy(&field, data, sizeof field); data += sizeof field; };
    take(net.feature);
    take(net.feature_bias);
    take(net.output);
    take(net.output_bias);
    return true;
}

void refresh(const Position& pos, Color view, i16* out) {
    const bool mirror = file_of(pos.king(view)) > 3;
    i16 acc[HIDDEN];
    std::memcpy(acc, net.feature_bias, sizeof acc);
    for (u64 b = pos.occ(); b;) {
        Square s = pop_lsb(b);
        const i16* w = net.feature[feature_index(view, pos.board[s], s, mirror)];
        for (int i = 0; i < HIDDEN; i++) acc[i] += w[i];
    }
    std::memcpy(out, acc, sizeof acc);
}

void apply(const i16* __restrict from, i16* __restrict to, const Dirty& d, Color view, bool mirror) {
    auto weights = [&](const Dirty::Item& x) { return net.feature[feature_index(view, x.pc, x.sq, mirror)]; };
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

// Sum of clamp(v, 0, QA)^2 * w. Weights are at most 127 in size, so clamp(v) * w fits in 16 bits.
i32 activate(const i16* v, const i16* w) {
#if defined(__AVX512BW__)
    const __m512i zero = _mm512_setzero_si512(), top = _mm512_set1_epi16(QA);
    __m512i sum = zero;
    for (int i = 0; i < HIDDEN; i += 32) {
        __m512i c = _mm512_min_epi16(_mm512_max_epi16(_mm512_load_si512(v + i), zero), top);
        sum = _mm512_add_epi32(sum, _mm512_madd_epi16(_mm512_mullo_epi16(c, _mm512_load_si512(w + i)), c));
    }
    return _mm512_reduce_add_epi32(sum);
#elif defined(__AVX2__)
    const __m256i zero = _mm256_setzero_si256(), top = _mm256_set1_epi16(QA);
    __m256i sum = zero;
    for (int i = 0; i < HIDDEN; i += 16) {
        __m256i c = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256((const __m256i*)(v + i)), zero), top);
        sum = _mm256_add_epi32(sum, _mm256_madd_epi16(_mm256_mullo_epi16(c, _mm256_load_si256((const __m256i*)(w + i))), c));
    }
    __m128i x = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
    x = _mm_add_epi32(x, _mm_shuffle_epi32(x, 0x4E));
    x = _mm_add_epi32(x, _mm_shuffle_epi32(x, 0xB1));
    return _mm_cvtsi128_si32(x);
#else
    i32 sum = 0;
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
    loaded = parse(arbor_net_data, size_t(arbor_net_end - arbor_net_data));
#endif
}

bool load(const std::string& path) {
    if (path.empty() || path == "hand") {
        loaded = false;
        return true;
    }
    std::ifstream in(path, std::ios::binary);
    std::vector<unsigned char> data((std::istreambuf_iterator<char>(in)), {});
    if (!parse(data.data(), data.size())) return false;
    loaded = true;
    return true;
}

int evaluate(const Position& pos, Accumulator* stack, int ply) {
    for (Color view : {WHITE, BLACK}) {
        int i = ply;
        while (i > 0 && !stack[i].ready[view] && !stack[i].dirty.mirror_change[view]) i--;
        if (!stack[i].ready[view]) {
            refresh(pos, view, stack[ply].v[view]);
        } else {
            const bool mirror = file_of(pos.king(view)) > 3;
            for (; i < ply; i++) {
                apply(stack[i].v[view], stack[i + 1].v[view], stack[i + 1].dirty, view, mirror);
                stack[i + 1].ready[view] = true;
            }
        }
        stack[ply].ready[view] = true;
    }
    const int b = output_bucket(popcount(pos.occ()));
    const Color us = pos.stm();
    i64 sum = activate(stack[ply].v[us], net.output[b]) + activate(stack[ply].v[~us], net.output[b] + HIDDEN);
    return int((sum / QA + net.output_bias[b]) * SCALE / (QA * QB));
}

}  // namespace nnue
