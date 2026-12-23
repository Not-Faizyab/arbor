#include "bitboard.h"

#include <vector>

u64 KNIGHT_ATT[64], KING_ATT[64], PAWN_ATT[2][64];
u64 BETWEEN[64][64], LINE[64][64];
SliderEntry BISHOP_ENTRY[64], ROOK_ENTRY[64];

namespace {

u64 bishop_table[0x1480], rook_table[0x19000];

constexpr int BISHOP_DIRS[4][2] = {{1, 1}, {1, -1}, {-1, 1}, {-1, -1}};
constexpr int ROOK_DIRS[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};

u64 walk(Square s, u64 occ, const int (&dirs)[4][2]) {
    u64 out = 0;
    for (auto& d : dirs)
        for (int f = file_of(s) + d[0], r = rank_of(s) + d[1]; f >= 0 && f < 8 && r >= 0 && r < 8; f += d[0], r += d[1]) {
            out |= bb(make_square(f, r));
            if (occ & bb(make_square(f, r))) break;
        }
    return out;
}

u64 step(Square s, int df, int dr) {
    int f = file_of(s) + df, r = rank_of(s) + dr;
    return f >= 0 && f < 8 && r >= 0 && r < 8 ? bb(make_square(f, r)) : 0;
}

void init_slider(SliderEntry (&entries)[64], u64* table, const int (&dirs)[4][2]) {
    [[maybe_unused]] Rng rng(0xA2B02);
    for (Square s = 0; s < 64; s++) {
        SliderEntry& e = entries[s];
        // Edge squares never change the attack set unless the piece stands on that edge.
        u64 edges = ((rank_bb(0) | rank_bb(7)) & ~rank_bb(rank_of(s))) | ((FILE_A | FILE_H) & ~file_bb(file_of(s)));
        e.mask = walk(s, 0, dirs) & ~edges;
        e.table = table;
        e.magic = 0;
        int bits = popcount(e.mask), size = 1 << bits;
        e.shift = 64 - bits;

        std::vector<u64> occs, atts;
        u64 occ = 0;
        do {
            occs.push_back(occ);
            atts.push_back(walk(s, occ, dirs));
            occ = (occ - e.mask) & e.mask;
        } while (occ);

#if defined(__BMI2__)
        for (int i = 0; i < size; i++) table[_pext_u64(occs[i], e.mask)] = atts[i];
#else
        for (bool ok = false; !ok;) {
            e.magic = rng.next() & rng.next() & rng.next();
            if (popcount((e.mask * e.magic) >> 56) < 6) continue;
            for (int i = 0; i < size; i++) table[i] = 0;
            ok = true;
            for (int i = 0; i < size && ok; i++) {
                u64& slot = table[(occs[i] * e.magic) >> e.shift];
                ok = !slot || slot == atts[i];  // attack sets are never empty
                slot = atts[i];
            }
        }
#endif
        table += size;
    }
}

}  // namespace

void init_bitboards() {
    static bool done = false;
    if (done) return;
    done = true;

    for (Square s = 0; s < 64; s++) {
        KNIGHT_ATT[s] = KING_ATT[s] = 0;
        for (int df = -2; df <= 2; df++)
            for (int dr = -2; dr <= 2; dr++) {
                if (abs(df * dr) == 2) KNIGHT_ATT[s] |= step(s, df, dr);
                if ((df || dr) && abs(df) < 2 && abs(dr) < 2) KING_ATT[s] |= step(s, df, dr);
            }
        PAWN_ATT[WHITE][s] = step(s, -1, 1) | step(s, 1, 1);
        PAWN_ATT[BLACK][s] = step(s, -1, -1) | step(s, 1, -1);
    }
    init_slider(BISHOP_ENTRY, bishop_table, BISHOP_DIRS);
    init_slider(ROOK_ENTRY, rook_table, ROOK_DIRS);

    for (Square a = 0; a < 64; a++)
        for (Square b = 0; b < 64; b++) {
            if (a == b) continue;
            if (bishop_attacks(a, 0) & bb(b)) {
                LINE[a][b] = (bishop_attacks(a, 0) & bishop_attacks(b, 0)) | bb(a) | bb(b);
                BETWEEN[a][b] = bishop_attacks(a, bb(b)) & bishop_attacks(b, bb(a));
            } else if (rook_attacks(a, 0) & bb(b)) {
                LINE[a][b] = (rook_attacks(a, 0) & rook_attacks(b, 0)) | bb(a) | bb(b);
                BETWEEN[a][b] = rook_attacks(a, bb(b)) & rook_attacks(b, bb(a));
            }
        }
}
