#include "position.h"

#include <cstring>
#include <sstream>

const char* const Position::START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

namespace {

struct Keys {
    u64 piece[13][64], ep[8], castling[16], side;
    Keys() {
        Rng rng(0xA4B08);
        for (auto& p : piece) for (u64& k : p) k = rng.next();
        for (u64& k : ep) k = rng.next();
        for (u64& k : castling) k = rng.next();
        side = rng.next();
    }
};
const Keys KEYS;

// Rights that survive a move touching each square.
constexpr u8 castling_mask(Square s) {
    switch (s) {
        case 0: return u8(~WQ);
        case 7: return u8(~WK);
        case 4: return u8(~(WK | WQ));
        case 56: return u8(~BQ);
        case 63: return u8(~BK);
        case 60: return u8(~(BK | BQ));
        default: return 0xFF;
    }
}

constexpr char PIECE_CHARS[] = "PpNnBbRrQqKk";

}  // namespace

void Position::put(Piece p, Square s) {
    board[s] = u8(p);
    types[type_of(p)] |= bb(s);
    colors[color_of(p)] |= bb(s);
    u64 k = KEYS.piece[p][s];
    key ^= k;
    if (type_of(p) == PAWN) pawn_key ^= k;
    else non_pawn_key[color_of(p)] ^= k;
}

void Position::remove(Square s) {
    Piece p = board[s];
    board[s] = NO_PIECE;
    types[type_of(p)] ^= bb(s);
    colors[color_of(p)] ^= bb(s);
    u64 k = KEYS.piece[p][s];
    key ^= k;
    if (type_of(p) == PAWN) pawn_key ^= k;
    else non_pawn_key[color_of(p)] ^= k;
}

u64 Position::attackers_to(Square s, u64 occ) const {
    return (PAWN_ATT[BLACK][s] & pieces(WHITE, PAWN)) | (PAWN_ATT[WHITE][s] & pieces(BLACK, PAWN)) |
           (KNIGHT_ATT[s] & types[KNIGHT]) | (KING_ATT[s] & types[KING]) |
           (bishop_attacks(s, occ) & (types[BISHOP] | types[QUEEN])) |
           (rook_attacks(s, occ) & (types[ROOK] | types[QUEEN]));
}

void Position::refresh_state() {
    Color us = stm(), them = ~us;
    Square ksq = king(us);
    u64 all = occ(), see_through = all ^ bb(ksq);

    threats = pawns_attack(them, pieces(them, PAWN)) | KING_ATT[king(them)];
    for (u64 b = pieces(them, KNIGHT); b;) threats |= KNIGHT_ATT[pop_lsb(b)];
    for (u64 b = colors[them] & (types[BISHOP] | types[QUEEN]); b;) threats |= bishop_attacks(pop_lsb(b), see_through);
    for (u64 b = colors[them] & (types[ROOK] | types[QUEEN]); b;) threats |= rook_attacks(pop_lsb(b), see_through);

    checkers = threats & bb(ksq) ? attackers_to(ksq, all) & colors[them] : 0;

    pinned = 0;
    u64 snipers = (bishop_attacks(ksq, 0) & (types[BISHOP] | types[QUEEN])) | (rook_attacks(ksq, 0) & (types[ROOK] | types[QUEEN]));
    for (snipers &= colors[them]; snipers;) {
        u64 between = BETWEEN[ksq][pop_lsb(snipers)] & all;
        if (between && !more_than_one(between)) pinned |= between & colors[us];
    }
}

std::optional<Position> Position::from_fen(const std::string& fen) {
    Position p;
    std::memset(&p, 0, sizeof p);
    std::memset(p.board, NO_PIECE, 64);
    std::istringstream in(fen);
    std::string placement, side = "w", rights = "-", ep = "-";
    int half = 0, full = 1;
    in >> placement >> side >> rights >> ep >> half >> full;

    int f = 0, r = 7;
    for (char c : placement) {
        if (c == '/') {
            if (f != 8 || --r < 0) return std::nullopt;
            f = 0;
        } else if (c >= '1' && c <= '8') {
            f += c - '0';
            if (f > 8) return std::nullopt;
        } else {
            const char* at = std::strchr(PIECE_CHARS, c);
            if (!at || !c || f > 7) return std::nullopt;
            p.put(Piece(at - PIECE_CHARS), make_square(f++, r));
        }
    }
    if (r != 0 || f != 8 || (side != "w" && side != "b")) return std::nullopt;
    if (popcount(p.pieces(WHITE, KING)) != 1 || popcount(p.pieces(BLACK, KING)) != 1) return std::nullopt;
    if (p.types[PAWN] & (rank_bb(0) | rank_bb(7))) return std::nullopt;
    if (popcount(p.colors[WHITE]) > 16 || popcount(p.colors[BLACK]) > 16) return std::nullopt;

    p.stm_ = side == "b";
    if (p.stm_) p.key ^= KEYS.side;

    // Drop castling rights whose king or rook is not at home.
    auto at = [&](Square s, Color c, PieceType t) { return p.board[s] == make_piece(c, t); };
    for (char c : rights) {
        if (c == 'K' && at(4, WHITE, KING) && at(7, WHITE, ROOK)) p.castling |= WK;
        if (c == 'Q' && at(4, WHITE, KING) && at(0, WHITE, ROOK)) p.castling |= WQ;
        if (c == 'k' && at(60, BLACK, KING) && at(63, BLACK, ROOK)) p.castling |= BK;
        if (c == 'q' && at(60, BLACK, KING) && at(56, BLACK, ROOK)) p.castling |= BQ;
    }
    p.key ^= KEYS.castling[p.castling];

    p.ep = NO_SQ;
    Color us = p.stm(), them = ~us;
    if (ep.size() == 2 && ep[0] >= 'a' && ep[0] <= 'h' && ep[1] == (us == WHITE ? '6' : '3')) {
        Square s = make_square(ep[0] - 'a', ep[1] - '1'), victim = s ^ 8;
        if (at(victim, them, PAWN) && p.board[s] == NO_PIECE && (PAWN_ATT[them][s] & p.pieces(us, PAWN))) {
            p.ep = u8(s);
            p.key ^= KEYS.ep[file_of(s)];
        }
    }
    p.rule50 = u16(std::min(std::max(half, 0), 100));
    p.ply = u16(std::max(0, full - 1) * 2 + p.stm_);

    // The side that just moved may not be in check.
    if (p.attackers_to(p.king(them), p.occ()) & p.colors[us]) return std::nullopt;
    p.refresh_state();
    return p;
}

std::string Position::fen() const {
    std::string s;
    for (int r = 7; r >= 0; r--) {
        int empty = 0;
        for (int f = 0; f < 8; f++) {
            Piece p = board[make_square(f, r)];
            if (p == NO_PIECE) { empty++; continue; }
            if (empty) s += char('0' + empty), empty = 0;
            s += PIECE_CHARS[p];
        }
        if (empty) s += char('0' + empty);
        if (r) s += '/';
    }
    s += stm() == WHITE ? " w " : " b ";
    if (castling & WK) s += 'K';
    if (castling & WQ) s += 'Q';
    if (castling & BK) s += 'k';
    if (castling & BQ) s += 'q';
    if (!castling) s += '-';
    s += ' ' + (ep == NO_SQ ? std::string("-") : square_name(ep));
    return s + ' ' + std::to_string(rule50) + ' ' + std::to_string(ply / 2 + 1);
}

void Position::make(Move m, Dirty& d) {
    Color us = stm(), them = ~us;
    Square from = m.from(), to = m.to();
    Piece pc = board[from], placed = m.is_promo() ? make_piece(us, m.promo()) : pc;

    d.adds = d.subs = 0;
    d.king_from = d.king_to = NO_SQ;
    auto do_remove = [&](Square s) { d.sub[d.subs++] = {board[s], u8(s)}; remove(s); };
    auto do_put = [&](Piece p, Square s) { d.add[d.adds++] = {u8(p), u8(s)}; put(p, s); };

    if (ep != NO_SQ) key ^= KEYS.ep[file_of(ep)], ep = NO_SQ;
    rule50++;
    ply++;
    since_null++;

    if (m.kind() == Move::EP) do_remove(to ^ 8), rule50 = 0;
    else if (board[to] != NO_PIECE) do_remove(to), rule50 = 0;

    do_remove(from);
    do_put(placed, to);

    if (type_of(pc) == PAWN) {
        rule50 = 0;
        if ((from ^ to) == 16) {
            Square behind = (from + to) / 2;
            if (PAWN_ATT[us][behind] & pieces(them, PAWN)) ep = u8(behind), key ^= KEYS.ep[file_of(ep)];
        }
    } else if (type_of(pc) == KING) {
        d.king_from = u8(from), d.king_to = u8(to), d.king_color = us;
        if (m.kind() == Move::CASTLE) {
            bool short_side = to > from;
            Square rook_from = short_side ? to + 1 : to - 2, rook_to = short_side ? to - 1 : to + 1;
            do_remove(rook_from);
            do_put(make_piece(us, ROOK), rook_to);
        }
    }

    u8 rights = castling & castling_mask(from) & castling_mask(to);
    if (rights != castling) key ^= KEYS.castling[castling] ^ KEYS.castling[rights], castling = rights;

    stm_ ^= 1;
    key ^= KEYS.side;
    refresh_state();
}

void Position::make_null() {
    if (ep != NO_SQ) key ^= KEYS.ep[file_of(ep)], ep = NO_SQ;
    rule50++;
    ply++;
    since_null = 0;
    stm_ ^= 1;
    key ^= KEYS.side;
    refresh_state();
}

bool Position::insufficient_material() const {
    if (types[PAWN] | types[ROOK] | types[QUEEN]) return false;
    return popcount(types[KNIGHT] | types[BISHOP]) <= 1;
}

bool Position::is_legal(Move m) const {
    if (!m) return false;
    if (m.kind() != Move::NORMAL) {
        MoveList list;
        generate<ALL>(*this, list);
        return list.contains(m);
    }
    if (m.v >> 12) return false;  // stray promotion bits
    Color us = stm();
    Square from = m.from(), to = m.to();
    Piece pc = board[from];
    if (pc == NO_PIECE || color_of(pc) != us || (colors[us] & bb(to))) return false;

    if (type_of(pc) == KING) return KING_ATT[from] & bb(to) & ~threats;
    if (type_of(pc) == PAWN) {
        if (rank_of(to) == 0 || rank_of(to) == 7) return false;
        int up = us == WHITE ? 8 : -8;
        bool push = to == from + up && board[to] == NO_PIECE;
        bool twice = to == from + 2 * up && rank_of(relative(us, from)) == 1 && board[from + up] == NO_PIECE && board[to] == NO_PIECE;
        bool take = PAWN_ATT[us][from] & bb(to) & colors[~us];
        if (!push && !twice && !take) return false;
    } else if (!(piece_attacks(type_of(pc), from, occ()) & bb(to))) {
        return false;
    }

    Square ksq = king(us);
    if (checkers) {
        if (more_than_one(checkers)) return false;
        if (!((checkers | BETWEEN[ksq][lsb(checkers)]) & bb(to))) return false;
    }
    return !(pinned & bb(from)) || (LINE[ksq][from] & bb(to));
}

// Does the capture sequence on the target square win at least `threshold`?
bool Position::see_ge(Move m, int threshold) const {
    if (m.kind() == Move::CASTLE) return threshold <= 0;
    Square from = m.from(), to = m.to();
    int on_square = SEE_VALUE[m.is_promo() ? m.promo() : type_of(board[from])];

    int balance = SEE_VALUE[captured(m)] - threshold;
    if (m.is_promo()) balance += SEE_VALUE[m.promo()] - SEE_VALUE[PAWN];
    if (balance < 0) return false;
    balance -= on_square;
    if (balance >= 0) return true;

    u64 all = (occ() ^ bb(from)) | bb(to);
    if (m.kind() == Move::EP) all ^= bb(to ^ 8);
    u64 diagonal = types[BISHOP] | types[QUEEN], straight = types[ROOK] | types[QUEEN];
    u64 attackers = attackers_to(to, all);
    Color side = ~stm();

    while (true) {
        attackers &= all;
        u64 mine = attackers & colors[side];
        if (!mine) break;
        int t = PAWN;
        while (!(mine & types[t])) t++;
        // The king may not capture into a remaining attacker.
        if (t == KING && (attackers & colors[~side])) break;

        all ^= bb(lsb(mine & types[t]));
        if (t == PAWN || t == BISHOP || t == QUEEN) attackers |= bishop_attacks(to, all) & diagonal;
        if (t == ROOK || t == QUEEN) attackers |= rook_attacks(to, all) & straight;

        side = ~side;
        balance = -balance - 1 - SEE_VALUE[t];
        if (balance >= 0) break;
    }
    // The side to move at the break has no good reply.
    return side != stm();
}
