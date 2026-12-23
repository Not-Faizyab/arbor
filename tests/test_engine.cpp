// Checks of network inference and of the search.
#include <cstdio>
#include <memory>

#include "../src/eval.h"
#include "../src/fortress.h"
#include "../src/policy.h"
#include "../src/search.h"
#include <cmath>

static int failures = 0;
#define CHECK(cond, ...) do { if (!(cond)) { failures++; printf("FAIL %s:%d ", __FILE__, __LINE__); printf(__VA_ARGS__); puts(""); } } while (0)

static void write_random_net(const char* path, u64 seed = 3) {
    using namespace nnue;
    Rng rng(seed);
    auto net = std::make_unique<Network>();
    for (auto& row : net->feature) for (i16& x : row) x = i16(rng.below(121) - 60);
    for (i16& x : net->feature_bias) x = i16(rng.below(200));
    auto small = [&](float r) { return (float(rng.below(20001)) / 10000 - 1) * r; };
    for (auto& bucket : net->dense1) for (auto& row : bucket) for (i8& x : row) x = i8(rng.below(255) - 127);
    for (auto& row : net->bias1) for (float& x : row) x = small(1);
    for (auto& bucket : net->dense2) for (auto& row : bucket) for (float& x : row) x = small(0.5f);
    for (auto& row : net->bias2) for (float& x : row) x = small(0.5f);
    for (auto& row : net->dense3) for (float& x : row) x = small(1);
    for (float& x : net->bias3) x = small(0.5f);
    CHECK(save(*net, path), "cannot write %s", path);
}

// Incremental updates must match a fresh computation, however many moves are pending.
static void network_updates() {
    using namespace nnue;
    Rng rng(11);
    std::unique_ptr<Accumulator[]> stack(new Accumulator[MAX_PLY + 1]), fresh(new Accumulator[1]);
    auto cache = std::make_unique<Cache>(), empty = std::make_unique<Cache>();
    cache->clear();
    int compared = 0, promotions = 0, castles = 0, en_passants = 0;
    for (int g = 0; g < 400; g++) {
        Position pos = *Position::from_fen(g % 4 ? Position::START_FEN : g % 8 ? "r3k2r/pPppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q2/PPPBBPpP/R3K2R w KQkq - 0 1" : "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1");
        stack[0].ready[0] = stack[0].ready[1] = false;
        stack[0].dirty = Dirty{};
        for (int ply = 0; ply < MAX_PLY - 1; ply++) {
            if (rng.below(3)) {
                fresh[0].ready[0] = fresh[0].ready[1] = false;
                fresh[0].dirty = Dirty{};
                empty->clear();
                int a = evaluate(pos, stack.get(), ply, *cache), b = evaluate(pos, fresh.get(), 0, *empty);
                CHECK(a == b, "%d != %d in %s", a, b, pos.fen().c_str());
                compared++;
            }
            MoveList list;
            generate<ALL>(pos, list);
            if (!list.size) break;
            Accumulator& next = stack[ply + 1];
            next.ready[0] = next.ready[1] = false;
            if (!pos.in_check() && rng.below(12) == 0) {
                pos.make_null();
                next.dirty = Dirty{};
                continue;
            }
            Move m = list.moves[rng.below(list.size)];
            for (Move x : list) if (x.kind() != Move::NORMAL && rng.below(2)) m = x;
            promotions += m.is_promo(), castles += m.kind() == Move::CASTLE, en_passants += m.kind() == Move::EP;
            pos.make(m, next.dirty);
        }
    }
    printf("network updates: %d positions compared (%d promotions, %d castlings, %d en passant)\n", compared, promotions, castles, en_passants);
    CHECK(promotions && castles && en_passants, "special moves were not covered");
}

// The move predictor must give proper probabilities, the same ones however the first layer was reached, and must
// refuse to work on top of a network it was not made for.
static void move_predictor() {
    Rng rng(9);
    auto net = std::make_unique<policy::Network>();
    for (auto& a : net->dense) for (auto& b : a) for (i8& x : b) x = i8(rng.below(41) - 20);
    auto fill = [&](float* x, size_t n) { for (size_t i = 0; i < n; i++) x[i] = float(rng.below(2001)) / 10000 - 0.1f; };
    fill(net->bias, policy::WIDTH);
    fill(&net->to[0][0][0], 6 * 64 * policy::WIDTH);
    fill(&net->from[0][0][0], 6 * 64 * policy::WIDTH);
    fill(&net->to_bias[0][0], 6 * 64);
    fill(&net->from_bias[0][0], 6 * 64);
    fill(&net->effect[0][0], 6 * policy::EFFECTS);
    fill(&net->doubt[0][0], nnue::BUCKETS * nnue::SUMMARY);
    fill(net->doubt_bias, nnue::BUCKETS);
    const char* path = "build/random_test.policy";
    CHECK(policy::save(*net, path) && policy::load(path), "cannot save and load a move predictor");

    std::unique_ptr<nnue::Accumulator[]> stack(new nnue::Accumulator[MAX_PLY + 1]), fresh(new nnue::Accumulator[1]);
    auto cache = std::make_unique<nnue::Cache>(), empty = std::make_unique<nnue::Cache>();
    cache->clear();
    int compared = 0;
    for (int g = 0; g < 60; g++) {
        Position pos = *Position::from_fen(Position::START_FEN);
        stack[0].ready[0] = stack[0].ready[1] = false;
        stack[0].dirty = Dirty{};
        for (int ply = 0; ply < MAX_PLY - 1; ply++) {
            MoveList all, quiet;
            generate<ALL>(pos, all);
            generate<QUIET>(pos, quiet);
            if (!all.size) break;
            if (quiet.size && rng.below(2)) {
                float a[256], b[256];
                empty->clear();
                fresh[0].ready[0] = fresh[0].ready[1] = false;
                fresh[0].dirty = Dirty{};
                policy::score(pos, stack.get(), ply, *cache, quiet, a);
                policy::score(pos, fresh.get(), 0, *empty, quiet, b);
                double sum = 0;
                bool same = true;
                for (int i = 0; i < quiet.size; i++) sum += std::exp(a[i]) / quiet.size, same &= a[i] == b[i];
                CHECK(same, "predictions depend on the path to %s", pos.fen().c_str());
                CHECK(std::fabs(sum - 1) < 1e-3, "probabilities add up to %f in %s", sum, pos.fen().c_str());
                compared++;
            }
            stack[ply + 1].ready[0] = stack[ply + 1].ready[1] = false;
            pos.make(all.moves[rng.below(all.size)], stack[ply + 1].dirty);
        }
    }
    printf("move predictor: %d positions compared\n", compared);
    write_random_net("build/random_other.net", 4);
    CHECK(nnue::load("build/random_other.net") && !policy::load(path), "accepted a predictor made for another network");
}

// The evaluation must not depend on which colour a side has.
static void colour_symmetry() {
    Rng rng(5);
    auto cache = std::make_unique<nnue::Cache>();
    cache->clear();
    for (int g = 0; g < 200; g++) {
        Position pos = *Position::from_fen(Position::START_FEN);
        for (int ply = 0; ply < 100; ply++) {
            MoveList list;
            generate<ALL>(pos, list);
            if (!list.size) break;
            pos.make(list.moves[rng.below(list.size)]);
            // Swap colours and turn the board upside down.
            std::string fen = pos.fen(), board = fen.substr(0, fen.find(' ')), flipped;
            for (size_t end = board.size() + 1; end > 0;) {
                size_t slash = board.rfind('/', end - 2), from = end >= 2 && slash != std::string::npos ? slash + 1 : 0;
                flipped += board.substr(from, end - 1 - from) + (from ? "/" : "");
                end = from;
            }
            for (char& c : flipped) if (isalpha(c)) c = char(c ^ 32);
            Position other = *Position::from_fen(flipped + (pos.stm() == WHITE ? " b - - 0 1" : " w - - 0 1"));
            CHECK(hand_eval(pos) == hand_eval(other), "hand evaluation: %d vs %d in %s", hand_eval(pos), hand_eval(other), fen.c_str());
            nnue::Accumulator a, b;
            a.ready[0] = a.ready[1] = b.ready[0] = b.ready[1] = false;
            CHECK(nnue::evaluate(pos, &a, 0, *cache) == nnue::evaluate(other, &b, 0, *cache), "network: %s", fen.c_str());
        }
    }
}

struct Puzzle { const char* fen; int depth; const char* best; int score; const char* what; };
static const Puzzle PUZZLES[] = {
    {"6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1", 6, "d1d8", MATE - 1, "back-rank mate in 1"},
    {"r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4", 6, "h5f7", MATE - 1, "scholar's mate"},
    {"8/8/8/8/8/5k2/8/5K1r w - - 0 1", 4, "0000", -MATE, "already mated"},
    {"kbK5/pp6/1P6/8/8/8/8/R7 w - - 0 1", 26, "a1a6", MATE - 3, "mate in 2 by zugzwang, which null-move pruning hides at low depth"},
    {"8/8/8/8/8/2k5/2p5/2K5 b - - 0 1", 12, nullptr, NO_SCORE, "pawn ending"},
    {"7k/8/8/8/8/8/8/KN6 w - - 0 1", 8, nullptr, 0, "knight alone cannot win"},
    {"4k3/8/8/8/8/8/4q3/K7 b - - 99 80", 6, nullptr, NO_SCORE, "50-move edge"},
};

static void search_puzzles() {
    Shared shared(16);
    auto worker = std::make_unique<Worker>(shared, 0);
    worker->quiet = true;
    for (const Puzzle& p : PUZZLES) {
        Position pos = *Position::from_fen(p.fen);
        shared.tt.clear();
        worker->clear();
        Limits limits;
        limits.depth = p.depth;
        shared.begin(limits, pos.stm(), 0);
        SearchResult r = worker->think(pos, {pos.key});
        MoveList list;
        generate<ALL>(pos, list);
        if (!list.size) {
            CHECK(!r.best, "%s: move in a finished game", p.what);
            continue;
        }
        CHECK(pos.is_legal(r.best), "%s: illegal move", p.what);
        CHECK(!p.best || move_name(r.best) == p.best, "%s: played %s, expected %s", p.what, move_name(r.best).c_str(), p.best);
        // Drawn scores carry a jitter of one point.
        CHECK(p.score == NO_SCORE || std::abs(r.score - p.score) <= (p.score == 0 ? 1 : 0), "%s: score %d, expected %d", p.what, r.score, p.score);
    }

    // The same search from a clean start must visit the same nodes.
    u64 nodes[2];
    for (u64& n : nodes) {
        Position pos = *Position::from_fen("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1");
        shared.tt.clear();
        worker->clear();
        Limits limits;
        limits.depth = 10;
        shared.begin(limits, pos.stm(), 0);
        worker->think(pos, {pos.key});
        n = worker->nodes();
    }
    CHECK(nodes[0] == nodes[1], "search is not reproducible: %llu vs %llu", (unsigned long long)nodes[0], (unsigned long long)nodes[1]);
}

static void fortress_proofs() {
    ProofLimits limits;
    limits.max_positions = 50000;
    std::string why;
    Certificate c;
    Position penrose = *Position::from_fen("8/p7/kpP5/qrp1b3/rpP2b2/pP4b1/P3K3/8 w - - 0 1");
    CHECK(prove_hold_stepwise(penrose, WHITE, limits, &c).verdict == ProofResult::PROVEN, "Penrose's position not proven");
    CHECK(check_certificate(c, penrose, WHITE, &why), "certificate rejected: %s", why.c_str());

    // The checker must notice a certificate with a hole in it, or for another position.
    Certificate holed = c;
    holed.entries.erase(holed.entries.begin() + 5);
    CHECK(!check_certificate(holed, penrose, WHITE), "accepted a certificate with a missing position");
    CHECK(!check_certificate(c, *Position::from_fen(Position::START_FEN), WHITE), "accepted a certificate for another position");

    // Lost positions must never be proven.
    for (const char* fen : {"8/8/8/4k3/8/8/8/KQ6 b - - 0 1", "8/8/8/4k3/8/8/8/KR6 b - - 0 1", "4k3/8/4K3/4P3/8/8/8/8 b - - 0 1", "4k3/8/4K3/8/4P3/8/8/8 w - - 0 1"})
        CHECK(prove_hold_stepwise(*Position::from_fen(fen), BLACK, limits).verdict != ProofResult::PROVEN, "proved a lost position: %s", fen);
    // The defender has the opposition here, and draws.
    Position drawn = *Position::from_fen("4k3/8/8/4K3/4P3/8/8/8 b - - 0 1");
    c.entries.clear();
    CHECK(prove_hold_stepwise(drawn, BLACK, limits, &c).verdict == ProofResult::PROVEN && check_certificate(c, drawn, BLACK), "king and pawn draw not proven");
}

int main() {
    init_bitboards();
    init_eval();
    fortress_proofs();
    search_puzzles();  // with the hand-written evaluation
    const char* path = "build/random_test.net";
    write_random_net(path);
    CHECK(nnue::load(path), "cannot load the test network");
    network_updates();
    colour_symmetry();
    move_predictor();
    puts(failures ? "FAILED" : "all engine tests passed");
    return failures != 0;
}
