// Self-play training data.
#pragma once
#include <string>

#include "types.h"

// One training position, 32 bytes.
struct Sample {
    u64 occ;        // occupied squares
    u8 pieces[16];  // piece on each occupied square in ascending order, 4 bits each
    i16 score;      // search score in centipawns for the side to move
    u8 result;      // game result for the side to move: 0 loss, 1 draw, 2 win
    u8 stm;
    u16 move;       // the move that was played, or 0 if not recorded
    u8 pad[2];
};
static_assert(sizeof(Sample) == 32);

struct GenOptions {
    std::string out;
    int threads = 4;
    u64 positions = 1000000;
    u64 nodes = 1500;  // soft node limit per move
    u64 seed = 1;
    int seconds = 0;   // stop after this long, if set
};
int generate_data(const GenOptions& opt);
