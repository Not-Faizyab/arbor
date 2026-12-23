// Searches random blockaded positions for ones where the side that is behind provably holds.
// usage: mine COUNT BUDGET SEED THREADS [bishops|rooks]   ->
// With "bishops", the attacker's extra pieces are bishops that cannot touch the defender's pawns.
// With "rooks", the pawns form a sealed wall and the attacker has extra rooks and perhaps a bishop.
// prints "FEN | defender | closed set size" for each proof
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <mutex>
#include <set>
#include <thread>

#include "../src/fortress.h"

static bool random_blockade(Rng& rng, Position& out, Color& defender, bool bishops, bool rooks) {
    Piece board[64];
    std::fill(board, board + 64, NO_PIECE);
    int pairs = 0;
    const int shade = rng.below(2);  // colour of the defender's pawn squares in bishop mode
    defender = Color(rng.below(2));
    int level = 2 + rng.below(3);
    for (int f = 0; f < 8; f++) {
        if (rooks) level += level == 2 ? 1 : level == 4 ? -1 : rng.below(2) * 2 - 1;  // a wall with no pawn breaks
        else level = std::clamp(level + rng.below(3) - 1, 2, 4);
        if (bishops && ((f + level + (defender == BLACK)) & 1) != shade) level += level < 4 ? 1 : -1;
        if (!rooks && rng.below(8) == 0) continue;  // an open file
        board[make_square(f, level)] = make_piece(WHITE, PAWN);
        board[make_square(f, level + 1)] = make_piece(BLACK, PAWN);
        pairs++;
    }
    if (pairs < 4) return false;
    auto place = [&](Color c, PieceType t) {
        for (int tries = 0; tries < 50; tries++) {
            Square s = relative(c, rng.below(32));  // on its own half
            if (board[s] == NO_PIECE) { board[s] = make_piece(c, t); return; }
        }
    };
    place(WHITE, KING), place(BLACK, KING);
    constexpr PieceType EXTRA[] = {KNIGHT, BISHOP, ROOK, QUEEN};
    constexpr int VALUE[] = {3, 3, 5, 9};
    int lead = 0;
    if (rooks) {
        for (int n = 1 + rng.below(2); n > 0; n--) place(~defender, ROOK), lead += 5;
        if (rng.below(2)) place(~defender, BISHOP), lead += 3;
    } else if (bishops) {
        // Every bishop beyond the first of its shade must once have been a pawn.
        for (int n = 1 + rng.below(std::min(2, 8 - pairs) + 1); n > 0; n--)
            for (int tries = 0; tries < 50; tries++) {
                Square s = rng.below(64);
                if (((file_of(s) + rank_of(s)) & 1) == shade || board[s] != NO_PIECE) continue;
                board[s] = make_piece(~defender, BISHOP), lead += 3;
                break;
            }
    } else for (int n = 1 + rng.below(2); n > 0; n--) { int k = rng.below(4); place(~defender, EXTRA[k]), lead += VALUE[k]; }
    if (!bishops && !rooks && rng.below(2)) { int k = rng.below(3); place(defender, EXTRA[k]), lead -= VALUE[k]; }
    if (lead < 2) return false;

    std::string fen;
    for (int r = 7; r >= 0; r--) {
        int gap = 0;
        for (int f = 0; f < 8; f++) {
            Piece p = board[make_square(f, r)];
            if (p == NO_PIECE) { gap++; continue; }
            if (gap) fen += char('0' + gap), gap = 0;
            fen += "PpNnBbRrQqKk"[p];
        }
        if (gap) fen += char('0' + gap);
        if (r) fen += '/';
    }
    auto pos = Position::from_fen(fen + (rng.below(2) ? " w - - 0 1" : " b - - 0 1"));
    if (!pos || pos->in_check()) return false;
    out = *pos;
    return true;
}

int main(int argc, char** argv) {
    if (argc < 5) return fputs("usage: mine COUNT BUDGET SEED THREADS\n", stderr), 1;
    init_bitboards();
    const std::string mode = argc > 5 ? argv[5] : "";
    if (!mode.empty() && mode != "bishops" && mode != "rooks") return fputs("modes: bishops, rooks\n", stderr), 1;
    const int count = atoi(argv[1]), threads = atoi(argv[4]);
    ProofLimits limits;
    limits.max_positions = strtoull(argv[2], nullptr, 10);
    const u64 seed = strtoull(argv[3], nullptr, 10);
    std::atomic<int> next{0}, proven{0}, failed{0}, unknown{0}, bad{0};
    std::mutex lock;
    auto run = [&](int id) {
        Rng rng(seed * 7919 + id);
        while (next++ < count) {
            Position pos;
            Color defender;
            while (!random_blockade(rng, pos, defender, mode == "bishops", mode == "rooks")) {}
            Certificate c;
            ProofResult r = prove_hold_stepwise(pos, defender, limits, &c);
            if (r.verdict == ProofResult::FAILED) failed++;
            if (r.verdict == ProofResult::OUT_OF_BUDGET) unknown++;
            if (r.verdict != ProofResult::PROVEN) continue;
            std::string why;
            if (!check_certificate(c, pos, defender, &why)) { bad++; fprintf(stderr, "BAD CERTIFICATE %s: %s\n", pos.fen().c_str(), why.c_str()); continue; }
            proven++;
            std::lock_guard guard(lock);
            printf("%s | %s | %zu\n", pos.fen().c_str(), defender == WHITE ? "white" : "black", r.closed_size);
            fflush(stdout);
        }
    };
    std::vector<std::thread> pool;
    for (int i = 0; i < threads; i++) pool.emplace_back(run, i);
    for (auto& t : pool) t.join();
    fprintf(stderr, "%d positions: %d proven, %d not holdable this way, %d out of budget, %d bad certificates\n", count, proven.load(), failed.load(), unknown.load(), bad.load());
}
