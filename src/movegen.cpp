#include "position.h"

namespace {

void add_promotions(MoveList& list, Square from, Square to, bool noisy, bool quiet) {
    if (noisy) list.add(Move(from, to, Move::PROMO, QUEEN));
    if (quiet)
        for (PieceType t : {KNIGHT, ROOK, BISHOP}) list.add(Move(from, to, Move::PROMO, t));
}

template <GenKind K, Color Us>
void generate_for(const Position& pos, MoveList& list) {
    constexpr Color Them = ~Us;
    constexpr int UP = Us == WHITE ? 8 : -8;
    constexpr u64 LAST = Us == WHITE ? rank_bb(7) : rank_bb(0);
    constexpr u64 THIRD = Us == WHITE ? rank_bb(2) : rank_bb(5);
    constexpr bool Noisy = K & NOISY, Quiet = K & QUIET;

    const u64 all = pos.occ(), empty = ~all, enemy = pos.colors[Them];
    const Square ksq = pos.king(Us);
    const u64 kinds = (Noisy ? enemy : 0) | (Quiet ? empty : 0);

    for (u64 t = KING_ATT[ksq] & ~pos.threats & kinds; t;) list.add(Move(ksq, pop_lsb(t)));
    if (more_than_one(pos.checkers)) return;

    // Squares that deal with a check, or every square when there is none.
    const u64 target = pos.checkers ? pos.checkers | BETWEEN[ksq][lsb(pos.checkers)] : ~0ull;

    for (PieceType t : {KNIGHT, BISHOP, ROOK, QUEEN})
        for (u64 b = pos.pieces(Us, t); b;) {
            Square from = pop_lsb(b);
            u64 to = piece_attacks(t, from, all) & kinds & target;
            if (pos.pinned & bb(from)) to &= LINE[ksq][from];
            while (to) list.add(Move(from, pop_lsb(to)));
        }

    const u64 pawns = pos.pieces(Us, PAWN);
    auto allowed = [&](Square from, Square to) { return !(pos.pinned & bb(from)) || (LINE[ksq][from] & bb(to)); };
    auto shift_up = [](u64 b) { return Us == WHITE ? b << 8 : b >> 8; };

    u64 push = shift_up(pawns) & empty;
    if constexpr (Quiet) {
        for (u64 b = shift_up(push & THIRD) & empty & target; b;) {
            Square to = pop_lsb(b), from = to - 2 * UP;
            if (allowed(from, to)) list.add(Move(from, to));
        }
        for (u64 b = push & target & ~LAST; b;) {
            Square to = pop_lsb(b), from = to - UP;
            if (allowed(from, to)) list.add(Move(from, to));
        }
    }
    for (u64 b = push & target & LAST; b;) {
        Square to = pop_lsb(b), from = to - UP;
        if (allowed(from, to)) add_promotions(list, from, to, Noisy, Quiet);
    }
    for (u64 b = pawns; b;) {
        Square from = pop_lsb(b);
        for (u64 t = PAWN_ATT[Us][from] & enemy & target; t;) {
            Square to = pop_lsb(t);
            if (!allowed(from, to)) continue;
            if (bb(to) & LAST) add_promotions(list, from, to, Noisy, Quiet);
            else if constexpr (Noisy) list.add(Move(from, to));
        }
    }

    if constexpr (Noisy)
        if (pos.ep != NO_SQ)
            for (u64 b = PAWN_ATT[Them][pos.ep] & pawns; b;) {
                // Two pawns leave the board at once, so test the king directly.
                Square from = pop_lsb(b), victim = pos.ep ^ 8;
                u64 after = (all ^ bb(from) ^ bb(victim)) | bb(pos.ep);
                if (!(pos.attackers_to(ksq, after) & enemy & ~bb(victim))) list.add(Move(from, pos.ep, Move::EP));
            }

    if constexpr (Quiet)
        if (!pos.checkers) {
            constexpr int BASE = Us == WHITE ? 0 : 56;
            constexpr u8 SHORT = Us == WHITE ? WK : BK, LONG = Us == WHITE ? WQ : BQ;
            if ((pos.castling & SHORT) && !(all & (0x60ull << BASE)) && !(pos.threats & (0x60ull << BASE)))
                list.add(Move(BASE + 4, BASE + 6, Move::CASTLE));
            if ((pos.castling & LONG) && !(all & (0x0Eull << BASE)) && !(pos.threats & (0x0Cull << BASE)))
                list.add(Move(BASE + 4, BASE + 2, Move::CASTLE));
        }
}

}  // namespace

template <GenKind K>
void generate(const Position& pos, MoveList& list) {
    if (pos.stm() == WHITE) generate_for<K, WHITE>(pos, list);
    else generate_for<K, BLACK>(pos, list);
}
template void generate<NOISY>(const Position&, MoveList&);
template void generate<QUIET>(const Position&, MoveList&);
template void generate<ALL>(const Position&, MoveList&);

u64 perft(const Position& pos, int depth) {
    MoveList list;
    generate<ALL>(pos, list);
    if (depth <= 1) return depth == 1 ? list.size : 1;
    u64 n = 0;
    for (Move m : list) {
        Position next = pos;
        next.make(m);
        n += perft(next, depth - 1);
    }
    return n;
}
