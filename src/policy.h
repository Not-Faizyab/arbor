// Two companions to the evaluation network, both built on what it has already computed.
//
// The move predictor guesses which quiet move is best, from the network's first layer. That layer is already computed for the evaluation, so a prediction costs one small integer layer per position and
// a short dot product per move. The search uses it to order quiet moves and to set how deeply each is searched:
// following Enhanced Realization Probability Search (Winands and Bjornsson), depth is spent by -log(probability).
//
// The doubt predictor guesses, from the network's last layers, how far off the evaluation is likely to be. The search
// prunes boldly where the evaluation can be trusted and carefully where it cannot.
#pragma once
#include <string>

#include "nnue.h"
#include "position.h"

namespace policy {

constexpr int WIDTH = 64;  // numbers that describe the position to the move scores
constexpr u32 MAGIC = 0x334C4F50;  // "POL3"
constexpr int EFFECTS = 256;       // kinds of thing a move can do, per piece type

// What a move does at once: what it flees, what it walks into, whether it gives check or attacks something bigger.
class Effects {
    const Position& pos;
    u64 by_pawn, by_minor, by_rook, bigger[6];
    Square their_king;

    int danger(Square s) const { return by_pawn & bb(s) ? 3 : by_minor & bb(s) ? 2 : pos.threats & bb(s) ? 1 : 0; }

public:
    explicit Effects(const Position& p) : pos(p) {
        const Color us = pos.stm(), them = ~us;
        const u64 all = pos.occ();
        by_pawn = pawns_attack(them, pos.pieces(them, PAWN));
        by_minor = by_rook = 0;
        for (u64 b = pos.pieces(them, KNIGHT); b;) by_minor |= KNIGHT_ATT[pop_lsb(b)];
        for (u64 b = pos.pieces(them, BISHOP); b;) by_minor |= bishop_attacks(pop_lsb(b), all);
        for (u64 b = pos.pieces(them, ROOK); b;) by_rook |= rook_attacks(pop_lsb(b), all);
        bigger[QUEEN] = bigger[KING] = 0;
        bigger[ROOK] = pos.pieces(them, QUEEN);
        bigger[KNIGHT] = bigger[BISHOP] = bigger[ROOK] | pos.pieces(them, ROOK);
        bigger[PAWN] = bigger[KNIGHT] | pos.pieces(them, KNIGHT) | pos.pieces(them, BISHOP);
        their_king = pos.king(them);
    }
    int index(Move m) const {
        const PieceType t = type_of(pos.moved(m));
        const Square from = m.from(), to = m.to();
        const u64 after = (pos.occ() ^ bb(from)) | bb(to);
        const u64 reach = t == PAWN ? PAWN_ATT[pos.stm()][to] : piece_attacks(t, to, after);
        const bool check = t != KING && (reach & bb(their_king)), threat = reach & bigger[t];
        const bool loose = reach & pos.colors[~pos.stm()] & ~pos.pieces(PAWN) & ~bigger[t];
        const bool rook_hits = t == QUEEN && (by_rook & bb(to));
        return danger(from) | danger(to) << 2 | check << 4 | threat << 5 | loose << 6 | rook_hits << 7;
    }
};

struct Network {
    alignas(64) i8 dense[WIDTH / nnue::L1][2 * nnue::HIDDEN / 4][nnue::L1 * 4];
    alignas(64) float bias[WIDTH];
    alignas(64) float to[6][64][WIDTH];    // by piece type and square, as the side to move sees the board
    alignas(64) float from[6][64][WIDTH];
    float to_bias[6][64], from_bias[6][64];
    float effect[6][EFFECTS];
    float doubt[nnue::BUCKETS][nnue::SUMMARY], doubt_bias[nnue::BUCKETS];
};

bool available();
void init();
bool load(const std::string& path);  // refuses a file made for a different evaluation network
bool save(const Network& net, const std::string& path);

// For each move, the natural logarithm of its probability times the number of moves: 0 means no better than chance.
void score(const Position& pos, nnue::Accumulator* stack, int ply, nnue::Cache& cache, const MoveList& moves, float* out);

// The likely size of the evaluation's error in centipawns, from the summary that nnue::evaluate gives.
int doubt(const Position& pos, const float* summary);

// A 14-bit label for how the network's middle layer sees the position. Positions it treats alike share a label.
inline int signature(const float* summary) {
    u32 bits = 0;
    for (int i = 0; i < nnue::L1; i++) bits |= u32(summary[i] > 0) << (2 * i) | u32(summary[nnue::L1 + i] > 0.25f) << (2 * i + 1);
    return int((bits * 0x9E3779B1u) >> 18);
}

}  // namespace policy
