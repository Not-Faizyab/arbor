// Checks of the rules of chess: known perft counts, and internal consistency on random games.
#include <chrono>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

#include "../src/position.h"

static int failures = 0;
#define CHECK(cond, ...) do { if (!(cond)) { failures++; printf("FAIL %s:%d ", __FILE__, __LINE__); printf(__VA_ARGS__); puts(""); } } while (0)

struct Case { const char* fen; int depth; u64 nodes; };
static const Case CASES[] = {
    {"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 6, 119060324},
    {"r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 5, 193690690},
    {"8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 6, 11030083},
    {"r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", 5, 15833292},
    {"rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 5, 89941194},
    {"r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10", 5, 164075551},
};

// Exact exchange value by full search over captures on one square, for checking see_ge.
static int slow_see(const Position& pos, Square to) {
    MoveList list;
    generate<NOISY>(pos, list);
    int best = 0;
    PieceType least = NO_TYPE;
    Move pick;
    for (Move m : list)
        if (m.to() == to && m.kind() == Move::NORMAL && type_of(pos.moved(m)) < least) least = type_of(pos.moved(m)), pick = m;
    if (pick) {
        Position next = pos;
        next.make(pick);
        best = std::max(best, SEE_VALUE[pos.captured(pick)] - slow_see(next, to));
    }
    return best;
}

static void random_games(int games) {
    Rng rng(7);
    long moves = 0, see_checked = 0;
    for (int g = 0; g < games; g++) {
        Position pos = *Position::from_fen(Position::START_FEN);
        for (int ply = 0; ply < 200; ply++) {
            // A fresh parse of the FEN must give the same state as incremental updates.
            Position again = *Position::from_fen(pos.fen());
            CHECK(again.key == pos.key && again.pawn_key == pos.pawn_key && again.non_pawn_key[0] == pos.non_pawn_key[0] &&
                  again.non_pawn_key[1] == pos.non_pawn_key[1], "keys differ: %s", pos.fen().c_str());
            CHECK(again.threats == pos.threats && again.pinned == pos.pinned && again.checkers == pos.checkers, "state differs: %s", pos.fen().c_str());

            MoveList all, noisy, quiet;
            generate<ALL>(pos, all);
            generate<NOISY>(pos, noisy);
            generate<QUIET>(pos, quiet);
            CHECK(all.size == noisy.size + quiet.size, "split generation: %s", pos.fen().c_str());

            // is_legal must agree with the generator on arbitrary 16-bit moves.
            for (int i = 0; i < 200; i++) {
                Move m(u16(rng.next()));
                if (i & 1) m = Move(u16(m.v & 4095));
                CHECK(pos.is_legal(m) == all.contains(m), "is_legal(%s) wrong: %s", move_name(m).c_str(), pos.fen().c_str());
            }
            for (Move m : all) CHECK(pos.is_legal(m), "is_legal rejects %s: %s", move_name(m).c_str(), pos.fen().c_str());

            // Without pins or checks on either side, see_ge must match the exact exchange value.
            for (Move m : noisy) {
                if (m.kind() != Move::NORMAL || rank_of(m.to()) == 0 || rank_of(m.to()) == 7) continue;
                Position flip = pos;
                if (pos.in_check() || pos.pinned) continue;
                flip.make_null();
                if (flip.pinned) continue;
                Position next = pos;
                next.make(m);
                if (next.in_check()) continue;
                int exact = SEE_VALUE[pos.captured(m)] - slow_see(next, m.to());
                if (pos.see_ge(m, exact) && !pos.see_ge(m, exact + 1)) see_checked++;
                else see_checked += 1 << 20;  // counted as a mismatch below
            }
            if (!all.size || pos.rule50 >= 100) break;
            pos.make(all.moves[rng.below(all.size)]);
            moves++;
        }
    }
    // Discovered pins during the exchange make a few mismatches legitimate.
    long bad = see_checked >> 20, good = see_checked & ((1 << 20) - 1);
    printf("random games: %ld positions, exchanges %ld agree, %ld differ\n", moves, good, bad);
    CHECK(bad * 50 < good, "too many exchange mismatches");
}

int main() {
    init_bitboards();
    auto t0 = std::chrono::steady_clock::now();
    std::vector<std::thread> pool;
    u64 got[std::size(CASES)];
    for (size_t i = 0; i < std::size(CASES); i++)
        pool.emplace_back([i, &got] { got[i] = perft(*Position::from_fen(CASES[i].fen), CASES[i].depth); });
    for (auto& t : pool) t.join();
    u64 total = 0;
    for (size_t i = 0; i < std::size(CASES); i++) {
        printf("perft %d %-72s %llu %s\n", CASES[i].depth, CASES[i].fen, (unsigned long long)got[i], got[i] == CASES[i].nodes ? "ok" : "WRONG");
        CHECK(got[i] == CASES[i].nodes, "expected %llu", (unsigned long long)CASES[i].nodes);
        total += got[i];
    }
    double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("%.0fM positions in %.2fs\n", total / 1e6, s);

    random_games(300);
    CHECK(!Position::from_fen("8/8/8/8/8/8/8/8 w - - 0 1"), "accepted a board with no kings");
    CHECK(!Position::from_fen("rnbqkbnr/pppppppp/8/8/7p/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"), "accepted 17 black men");
    CHECK(!Position::from_fen("4k3/8/8/8/8/8/8/4R1K b - - 0 1"), "accepted a short rank");
    CHECK(!Position::from_fen("4k3/8/8/8/8/8/8/4R1K1 w - - 0 1"), "accepted a capturable king");
    puts(failures ? "FAILED" : "all rules tests passed");
    return failures != 0;
}
