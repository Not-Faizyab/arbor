// Neural network evaluation: (768 -> HIDDEN) x 2 -> 1, squared clipped activation, output buckets by piece count.
// Each side sees the board from its own point of view, mirrored so that its king is on files a-d.
#pragma once
#include <string>

#include "position.h"

namespace nnue {

constexpr int INPUTS = 768, HIDDEN = 256, BUCKETS = 8;
constexpr int QA = 255, QB = 64, SCALE = 400;
constexpr u32 MAGIC = 0x31425241;  // "ARB1"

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

inline int feature_index(Color view, Piece pc, Square sq, bool mirror) {
    return ((color_of(pc) != view) * 6 + type_of(pc)) * 64 + (sq ^ (view * 56) ^ (mirror * 7));
}
inline int output_bucket(int pieces) { return (pieces - 1) / 4; }

bool available();
void init();                              // use the network built into the program, if any
bool load(const std::string& path);       // an empty path or "hand" selects the hand-written evaluation
int evaluate(const Position& pos, Accumulator* stack, int ply);

}  // namespace nnue
