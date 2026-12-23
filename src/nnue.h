// Neural network evaluation: (768 x king regions -> HIDDEN) x 2 -> 1, squared clipped activation,
// output buckets by piece count. Each side sees the board from its own point of view, mirrored so that its
// king is on files a-d, with separate input weights for each region the king can stand in.
#pragma once
#include <string>

#include "position.h"

#ifndef ARBOR_HIDDEN
#define ARBOR_HIDDEN 256
#endif
#ifndef ARBOR_REGIONS
#define ARBOR_REGIONS 1
#endif

namespace nnue {

constexpr int HIDDEN = ARBOR_HIDDEN, REGIONS = ARBOR_REGIONS, BUCKETS = 8;
constexpr int INPUTS = 768 * REGIONS;
constexpr int QA = 255, QB = 64, SCALE = 400;
constexpr u32 MAGIC = 0x32425241;  // "ARB2"
static_assert(HIDDEN % 32 == 0);

struct Network {
    alignas(64) i16 feature[INPUTS][HIDDEN];
    alignas(64) i16 feature_bias[HIDDEN];
    alignas(64) i16 output[BUCKETS][2 * HIDDEN];
    i32 output_bias[BUCKETS];
};

struct Accumulator {
    alignas(64) i16 v[2][HIDDEN];
    bool ready[2];
    Dirty dirty;  // how this position differs from the one before it on the stack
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
int evaluate(const Position& pos, Accumulator* stack, int ply);

}  // namespace nnue
