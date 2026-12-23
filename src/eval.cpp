#include "eval.h"

#include <algorithm>

namespace {

struct S {
    int mg = 0, eg = 0;
    S& operator+=(S o) { mg += o.mg; eg += o.eg; return *this; }
    S& operator-=(S o) { mg -= o.mg; eg -= o.eg; return *this; }
    friend S operator*(S a, int k) { return {a.mg * k, a.eg * k}; }
    friend S operator+(S a, S b) { return {a.mg + b.mg, a.eg + b.eg}; }
};

constexpr S MATERIAL[6] = {{88, 115}, {340, 315}, {360, 330}, {480, 570}, {1010, 1040}, {0, 0}};
constexpr int PHASE[6] = {0, 1, 1, 2, 4, 0};  // 24 in the starting position

constexpr S PASSED[8] = {{0, 0}, {2, 12}, {4, 18}, {10, 38}, {32, 70}, {70, 125}, {110, 190}, {0, 0}};
constexpr S ISOLATED = {-12, -14}, DOUBLED = {-8, -20}, SUPPORTED = {9, 7}, BACKED_PASSER = {8, 15};
constexpr S BISHOP_PAIR = {28, 52}, ROOK_OPEN = {34, 8}, ROOK_HALF_OPEN = {14, 6}, ROOK_ON_SEVENTH = {6, 24};
constexpr S OUTPOST = {24, 14}, PAWN_THREAT = {52, 36}, MINOR_THREAT = {34, 28}, HANGING = {20, 18};
constexpr S MOBILITY[6] = {{}, {5, 5}, {5, 6}, {3, 6}, {2, 5}, {}};
constexpr int MOBILITY_BASE[6] = {0, 4, 6, 6, 12, 0};
constexpr int ATTACK_WEIGHT[6] = {0, 22, 20, 30, 44, 0};
constexpr int SHIELD_MISSING = 15, KING_OPEN_FILE = 24;
constexpr int TEMPO = 16;

S SQUARE[6][64];             // material and placement for white
u64 PASSED_MASK[2][64];      // enemy pawns here stop a passer
u64 ADJACENT_FILES[8];

int from_edge(int x) { return std::min(x, 7 - x); }

template <Color Us>
S side_score(const Position& pos, int& danger) {
    constexpr Color Them = ~Us;
    const u64 all = pos.occ(), ours = pos.pieces(Us, PAWN), theirs = pos.pieces(Them, PAWN);
    const u64 their_pawn_att = pawns_attack<Them>(theirs), our_pawn_att = pawns_attack<Us>(ours);
    const u64 blocked = ours & (Us == WHITE ? all >> 8 : all << 8);
    const u64 area = ~(their_pawn_att | pos.pieces(Us, KING) | blocked);
    const Square their_king = pos.king(Them), our_king = pos.king(Us);
    const u64 zone = KING_ATT[their_king] | bb(their_king);
    S s;

    for (u64 b = ours; b;) {
        Square sq = pop_lsb(b);
        int f = file_of(sq), r = rank_of(relative(Us, sq));
        s += SQUARE[PAWN][relative(Us, sq)];
        bool supported = our_pawn_att & bb(sq);
        if (supported) s += SUPPORTED;
        if (!(ours & ADJACENT_FILES[f])) s += ISOLATED;
        u64 ahead = PASSED_MASK[Us][sq] & file_bb(f);
        if (ours & ahead) s += DOUBLED;
        else if (!(theirs & PASSED_MASK[Us][sq])) {
            s += PASSED[r];
            if (supported) s += BACKED_PASSER;
            if (r >= 3) {
                Square stop = sq + (Us == WHITE ? 8 : -8);
                auto dist = [&](Square k) { return std::max(abs(file_of(k) - file_of(stop)), abs(rank_of(k) - rank_of(stop))); };
                s.eg += (dist(their_king) * 5 - dist(our_king) * 3) * (r - 2);
                if (all & bb(stop)) s.eg -= 9 * (r - 2);
            }
        }
    }

    int attackers = 0, weight = 0;
    u64 minor_att = 0, all_att = our_pawn_att | KING_ATT[our_king];
    for (PieceType t : {KNIGHT, BISHOP, ROOK, QUEEN})
        for (u64 b = pos.pieces(Us, t); b;) {
            Square sq = pop_lsb(b), rel = relative(Us, sq);
            s += SQUARE[t][rel];
            // Sliders see through their own queen and rooks.
            u64 seen = t == BISHOP ? all ^ pos.pieces(Us, QUEEN) : t == ROOK ? all ^ pos.pieces(Us, QUEEN) ^ pos.pieces(Us, ROOK) : all;
            u64 att = piece_attacks(t, sq, seen);
            if (pos.pinned & bb(sq)) att &= LINE[pos.king(pos.stm())][sq];
            all_att |= att;
            if (t <= BISHOP) minor_att |= att;
            s += MOBILITY[t] * (popcount(att & area) - MOBILITY_BASE[t]);
            if (att & zone) attackers++, weight += ATTACK_WEIGHT[t] + 8 * popcount(att & zone);
            if (t <= BISHOP) {
                int r = rank_of(rel);
                if (r >= 3 && r <= 5 && (our_pawn_att & bb(sq)) && !(theirs & PASSED_MASK[Us][sq] & ADJACENT_FILES[file_of(sq)])) s += OUTPOST;
            } else if (t == ROOK) {
                u64 file = file_bb(file_of(sq));
                if (!(ours & file)) s += theirs & file ? ROOK_HALF_OPEN : ROOK_OPEN;
                if (rank_of(rel) == 6 && rank_of(relative(Us, their_king)) >= 6) s += ROOK_ON_SEVENTH;
            }
        }
    if (more_than_one(pos.pieces(Us, BISHOP))) s += BISHOP_PAIR;

    const u64 their_pieces = pos.colors[Them] & ~pos.pieces(PAWN) & ~pos.pieces(KING);
    s += PAWN_THREAT * popcount(our_pawn_att & their_pieces);
    s += MINOR_THREAT * popcount(minor_att & pos.colors[Them] & (pos.pieces(ROOK) | pos.pieces(QUEEN)));
    s += HANGING * popcount(all_att & pos.colors[Them] & ~their_pawn_att & ~KING_ATT[their_king] & ~pos.pieces(KING));

    s += SQUARE[KING][relative(Us, our_king)];

    // Danger to their king, scored for us in the middlegame.
    if (attackers >= 2) {
        for (int f = std::max(0, file_of(their_king) - 1); f <= std::min(7, file_of(their_king) + 1); f++) {
            if (!(theirs & file_bb(f))) weight += SHIELD_MISSING + (ours & file_bb(f) ? 0 : KING_OPEN_FILE);
        }
        if (!pos.pieces(Us, QUEEN)) weight /= 3;
        danger = std::min(weight * weight / 160, 700);
    }
    return s;
}

}  // namespace

void init_eval() {
    for (int f = 0; f < 8; f++) ADJACENT_FILES[f] = (f ? file_bb(f - 1) : 0) | (f < 7 ? file_bb(f + 1) : 0);
    for (Square s = 0; s < 64; s++) {
        const int f = file_of(s), r = rank_of(s);
        u64 span = file_bb(f) | ADJACENT_FILES[f], up = 0, down = 0;
        for (int i = r + 1; i < 8; i++) up |= rank_bb(i);
        for (int i = 0; i < r; i++) down |= rank_bb(i);
        PASSED_MASK[WHITE][s] = span & up;
        PASSED_MASK[BLACK][s] = span & down;

        const int ef = from_edge(f), er = from_edge(r), centre = ef + er;  // 0 in a corner, 6 in the middle
        S p[6];
        bool central = f == 3 || f == 4;
        p[PAWN] = {(central ? 6 * std::min(r, 4) : 2 * r - 4) + (r == 1 && central ? -14 : 0) - (ef == 0 ? 6 : 0), 5 * std::max(0, r - 2)};
        p[KNIGHT] = {9 * centre - 34 + (r >= 3 && r <= 5 ? 8 : 0) - (r == 0 ? 6 : 0), 7 * centre - 24};
        p[BISHOP] = {4 * centre - 10 - (r == 0 ? 10 : 0) + ((f == r || f + r == 7) ? 8 : 0), 3 * centre - 9};
        p[ROOK] = {3 * ef - 5 + (r == 6 ? 10 : 0), r >= 4 ? 8 : 0};
        p[QUEEN] = {centre - 4 - (r >= 1 && r <= 3 ? 0 : 3), 6 * centre - 18};
        // Castled squares are good early; the middle is good late.
        int safety = r == 0 ? (f == 6 || f == 1 ? 36 : f == 2 || f == 7 || f == 0 ? 22 : f == 5 ? -4 : 0) : -22 * std::min(r, 4) - 4 * ef;
        p[KING] = {safety, 10 * centre - 34};
        for (int t = 0; t < 6; t++) SQUARE[t][s] = MATERIAL[t] + p[t];
    }
}

int hand_eval(const Position& pos) {
    int danger_to_black = 0, danger_to_white = 0;
    S s = side_score<WHITE>(pos, danger_to_black);
    s -= side_score<BLACK>(pos, danger_to_white);
    s.mg += danger_to_black - danger_to_white;

    int phase = 0;
    for (PieceType t : {KNIGHT, BISHOP, ROOK, QUEEN}) phase += PHASE[t] * popcount(pos.pieces(t));
    phase = std::min(phase, 24);

    // A side without pawns finds it hard to win with a small edge.
    int eg = s.eg;
    Color strong = eg > 0 ? WHITE : BLACK;
    if (!pos.pieces(strong, PAWN)) {
        auto value = [&](Color c) { return 3 * popcount(pos.colors[c] & (pos.types[KNIGHT] | pos.types[BISHOP])) + 5 * popcount(pos.pieces(c, ROOK)) + 9 * popcount(pos.pieces(c, QUEEN)); };
        int lead = value(strong) - value(~strong);
        eg = value(strong) <= 3 ? eg / 16 : lead <= 3 ? eg / 4 : eg;
    } else if (popcount(pos.types[BISHOP]) == 2 && !(pos.types[KNIGHT] | pos.types[ROOK] | pos.types[QUEEN]) && popcount(pos.pieces(WHITE, BISHOP)) == 1) {
        constexpr u64 DARK = 0xAA55AA55AA55AA55ull;
        if (popcount(pos.types[BISHOP] & DARK) == 1) eg = eg * 5 / 8;  // opposite-coloured bishops
    }

    int score = (s.mg * phase + eg * (24 - phase)) / 24;
    return (pos.stm() == WHITE ? score : -score) + TEMPO;
}
