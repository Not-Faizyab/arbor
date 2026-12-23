// Board state. Moves are made on a copy, so there is no undo.
#pragma once
#include <optional>
#include <string>

#include "bitboard.h"
#include "types.h"

// Pieces that appeared on and vanished from squares, for incremental network updates.
struct Dirty {
    struct Item { u8 pc, sq; };
    Item add[2], sub[2];
    u8 adds = 0, subs = 0;
    // Set when a king moved, because each side's view of the board depends on where its king stands.
    u8 king_from = 64, king_to = 64;
    Color king_color = WHITE;
};

struct Position {
    u64 types[6];
    u64 colors[2];
    u64 key, pawn_key, non_pawn_key[2];
    u64 checkers;  // enemy pieces giving check
    u64 pinned;    // our pieces pinned to our king
    u64 threats;   // squares the enemy attacks, looking through our king
    u8 board[64];
    u8 castling;
    u8 ep;  // only set when an enemy pawn could pseudo-legally capture there
    u8 stm_;
    u16 rule50;
    u16 ply;        // since the start of the game
    u16 since_null; // plies since the last null move, which no repetition may cross

    static const char* const START_FEN;
    static std::optional<Position> from_fen(const std::string& fen);
    std::string fen() const;

    Color stm() const { return Color(stm_); }
    u64 occ() const { return colors[WHITE] | colors[BLACK]; }
    u64 pieces(PieceType t) const { return types[t]; }
    u64 pieces(Color c, PieceType t) const { return types[t] & colors[c]; }
    Square king(Color c) const { return lsb(pieces(c, KING)); }
    bool in_check() const { return checkers; }
    bool has_non_pawns(Color c) const { return colors[c] & ~(types[PAWN] | types[KING]); }

    Piece moved(Move m) const { return board[m.from()]; }
    PieceType captured(Move m) const { return m.kind() == Move::EP ? PAWN : type_of(board[m.to()]); }
    bool is_noisy(Move m) const { return m.kind() == Move::EP || m.is_promo() || board[m.to()] != NO_PIECE; }

    u64 attackers_to(Square s, u64 occ) const;
    bool is_legal(Move m) const;  // for moves from the hash table or other untrusted places
    bool see_ge(Move m, int threshold) const;
    bool insufficient_material() const;

    void make(Move m, Dirty& d);
    void make(Move m) { Dirty d; make(m, d); }
    void make_null();

private:
    void put(Piece p, Square s);
    void remove(Square s);
    void refresh_state();
};

constexpr int SEE_VALUE[7] = {100, 320, 330, 500, 950, 0, 0};

enum GenKind { NOISY = 1, QUIET = 2, ALL = 3 };

// Legal moves. NOISY holds captures, en passant and queen promotions; QUIET holds the rest.
template <GenKind K>
void generate(const Position& pos, MoveList& list);

u64 perft(const Position& pos, int depth);
