// Neural network evaluation: (768 x king regions -> HIDDEN) x 2 -> 16 -> 32 -> 1.
//
// Each side sees the board from its own point of view, mirrored so that its king is on files a-d, with separate
// input weights for each region the king can stand in. That first layer is updated move by move in integers.
// The small layers after it are chosen by piece count. The first of the 16 also feeds straight into the output,
// so a network with nothing learned in the small layers is an ordinary single-layer one.
#pragma once
#include <string>

#include "position.h"

#ifndef ARBOR_HIDDEN
#define ARBOR_HIDDEN 768
#endif
#ifndef ARBOR_REGIONS
#define ARBOR_REGIONS 4
#endif

namespace nnue {

constexpr int HIDDEN = ARBOR_HIDDEN, REGIONS = ARBOR_REGIONS, BUCKETS = 8;
constexpr int INPUTS = 768 * REGIONS;
constexpr int L1 = 16, L2 = 32;
constexpr int QA = 255, QB = 64, QACT = 127, SCALE = 400;
constexpr u32 MAGIC = 0x33425241;  // "ARB3"
static_assert(HIDDEN % 32 == 0);

struct Network {
    alignas(64) i16 feature[INPUTS][HIDDEN];
    alignas(64) i16 feature_bias[HIDDEN];
    alignas(64) i8 dense1[BUCKETS][2 * HIDDEN / 4][L1 * 4];  // for each group of 4 inputs: 4 weights per neuron
    alignas(64) float bias1[BUCKETS][L1];
    alignas(64) float dense2[BUCKETS][2 * L1][L2];
    alignas(64) float bias2[BUCKETS][L2];
    alignas(64) float dense3[BUCKETS][L2];
    float bias3[BUCKETS];
};

struct Accumulator {
    alignas(64) i16 v[2][HIDDEN];
    bool ready[2];
    Dirty dirty;  // how this position differs from the one before it on the stack
};

// The last position seen from each king region, so that a king changing region only costs the differences.
struct Cache {
    struct Entry {
        alignas(64) i16 v[HIDDEN];
        u64 pieces[12];
        bool filled;
    };
    Entry entry[2][2 * REGIONS];
    void clear() { for (auto& side : entry) for (Entry& e : side) e.filled = false; }
};

// King regions by rank, then by file a-d, seen from the king's own side.
constexpr int region_of(Square relative_king) {
    const int f = file_of(relative_king) > 3 ? 7 - file_of(relative_king) : file_of(relative_king), r = rank_of(relative_king);
    if constexpr (REGIONS == 1) return 0;
    else if constexpr (REGIONS == 4) return r == 0 ? f / 2 : r == 1 ? 2 : 3;
    else {
        static_assert(REGIONS == 1 || REGIONS == 4 || REGIONS == 8);
        return r == 0 ? f : r == 1 ? 4 + f / 2 : r <= 3 ? 6 : 7;
    }
}

// How one side looks at the board: fixed as long as its king stays in the same region and half.
struct View {
    int base, flip;
    View(Color side, Square king)
        : base(region_of(relative(side, king)) * 768), flip((side * 56) ^ (file_of(king) > 3 ? 7 : 0)), side_(side) {}
    int index(Piece pc, Square sq) const { return base + ((color_of(pc) != side_) * 6 + type_of(pc)) * 64 + (sq ^ flip); }
    int slot() const { return base / 768 * 2 + ((flip & 7) != 0); }  // which cache entry this view uses
    bool operator==(const View& o) const { return base == o.base && flip == o.flip; }

private:
    Color side_;
};
inline int output_bucket(int pieces) { return (pieces - 1) / 4; }

bool available();
void init();                              // use the network built into the program, if any
bool load(const std::string& path);       // an empty path or "hand" selects the hand-written evaluation
bool save(const Network& net, const std::string& path);
bool read(Network& net, const std::string& path);
// `summary`, if given, receives what the last small layer worked from: SUMMARY numbers from 0 to 1.
constexpr int SUMMARY = 2 * L1 + L2;
int evaluate(const Position& pos, Accumulator* stack, int ply, Cache& cache, float* summary = nullptr);

// The first layer's output for this position, side to move first: 2 * HIDDEN numbers from 0 to QACT.
void activations(const Position& pos, Accumulator* stack, int ply, Cache& cache, u8* out);
// One small integer layer on top of that: 16 sums.
void dense_sums(const u8* in, const i8 (*weights)[L1 * 4], i32* out);
u64 fingerprint();  // identifies the network, which others may be built on

}  // namespace nnue
