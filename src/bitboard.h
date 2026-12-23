// Bitboard helpers and attack tables.
#pragma once
#include <bit>
#if defined(__BMI2__)
#include <immintrin.h>
#endif
#include "types.h"

constexpr u64 FILE_A = 0x0101010101010101ull;
constexpr u64 FILE_H = FILE_A << 7;
constexpr u64 RANK_1 = 0xFFull;
constexpr u64 file_bb(int f) { return FILE_A << f; }
constexpr u64 rank_bb(int r) { return RANK_1 << (8 * r); }
constexpr u64 bb(Square s) { return 1ull << s; }

inline int popcount(u64 b) { return std::popcount(b); }
inline Square lsb(u64 b) { return std::countr_zero(b); }
inline Square pop_lsb(u64& b) {
    Square s = lsb(b);
    b &= b - 1;
    return s;
}
constexpr bool more_than_one(u64 b) { return b & (b - 1); }

struct SliderEntry {
    u64* table;
    u64 mask;
    u64 magic;
    int shift;
    u64 lookup(u64 occ) const {
#if defined(__BMI2__)
        return table[_pext_u64(occ, mask)];
#else
        return table[((occ & mask) * magic) >> shift];
#endif
    }
};

extern u64 KNIGHT_ATT[64], KING_ATT[64], PAWN_ATT[2][64];
extern u64 BETWEEN[64][64];  // squares strictly between two aligned squares, else 0
extern u64 LINE[64][64];     // the whole line through two aligned squares, else 0
extern SliderEntry BISHOP_ENTRY[64], ROOK_ENTRY[64];

void init_bitboards();

inline u64 bishop_attacks(Square s, u64 occ) { return BISHOP_ENTRY[s].lookup(occ); }
inline u64 rook_attacks(Square s, u64 occ) { return ROOK_ENTRY[s].lookup(occ); }
inline u64 queen_attacks(Square s, u64 occ) { return bishop_attacks(s, occ) | rook_attacks(s, occ); }

inline u64 piece_attacks(PieceType t, Square s, u64 occ) {
    switch (t) {
        case KNIGHT: return KNIGHT_ATT[s];
        case BISHOP: return bishop_attacks(s, occ);
        case ROOK: return rook_attacks(s, occ);
        case QUEEN: return queen_attacks(s, occ);
        case KING: return KING_ATT[s];
        default: return 0;
    }
}

// All squares attacked by a set of pawns.
template <Color C>
constexpr u64 pawns_attack(u64 p) {
    if constexpr (C == WHITE) return ((p & ~FILE_A) << 7) | ((p & ~FILE_H) << 9);
    else return ((p & ~FILE_A) >> 9) | ((p & ~FILE_H) >> 7);
}
inline u64 pawns_attack(Color c, u64 p) { return c == WHITE ? pawns_attack<WHITE>(p) : pawns_attack<BLACK>(p); }
