#include "datagen.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <mutex>
#include <thread>

#include "search.h"

namespace {

Sample pack(const Position& pos, int score, Move move) {
    Sample s{};
    s.occ = pos.occ();
    int i = 0;
    for (u64 b = s.occ; b; i++) s.pieces[i / 2] |= u8(pos.board[pop_lsb(b)] << (4 * (i & 1)));
    s.score = i16(score);
    s.stm = u8(pos.stm());
    s.move = move.v;
    return s;
}

// Plays random moves from the start. Fails if the game ends on the way.
bool random_opening(Position& pos, std::vector<u64>& keys, Rng& rng) {
    pos = *Position::from_fen(Position::START_FEN);
    keys = {pos.key};
    for (int n = 8 + rng.below(2); n > 0; n--) {
        MoveList list;
        generate<ALL>(pos, list);
        if (!list.size) return false;
        pos.make(list.moves[rng.below(list.size)]);
        keys.push_back(pos.key);
    }
    MoveList list;
    generate<ALL>(pos, list);
    return list.size > 0;
}

}  // namespace

int generate_data(const GenOptions& opt) {
    FILE* out = fopen(opt.out.c_str(), "ab");
    if (!out) {
        fprintf(stderr, "cannot write %s\n", opt.out.c_str());
        return 1;
    }
    std::mutex lock;
    std::atomic<u64> written{0}, games{0}, results[3] = {};
    auto start = std::chrono::steady_clock::now();
    auto seconds = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(); };
    auto finished = [&] { return written >= opt.positions || (opt.seconds && seconds() >= opt.seconds); };

    auto run = [&](int id) {
        Rng rng(opt.seed * 1000003 + id);
        for (int i = 0; i < 8; i++) rng.next();
        Shared shared(8);
        auto worker = std::make_unique<Worker>(shared, 0);
        worker->quiet = true;
        Limits limits;
        limits.soft_nodes = opt.nodes;
        limits.nodes = opt.nodes * 8;

        while (!finished()) {
            Position pos;
            std::vector<u64> keys;
            if (!random_opening(pos, keys, rng)) continue;
            shared.tt.clear();
            worker->clear();

            std::vector<Sample> game;
            int white_result = -1, winning = 0, drawish = 0;
            bool first = true;
            while (white_result < 0) {
                MoveList list;
                generate<ALL>(pos, list);
                if (!list.size) {
                    white_result = !pos.in_check() ? 1 : pos.stm() == WHITE ? 0 : 2;
                    break;
                }
                int repeats = 0;
                for (u64 k : keys) repeats += k == pos.key;
                if (pos.rule50 >= 100 || repeats >= 3 || pos.insufficient_material() || keys.size() > 600) {
                    white_result = 1;
                    break;
                }
                shared.begin(limits, pos.stm(), 0);
                SearchResult r = worker->think(pos, keys);
                if (first && std::abs(r.score) > 600) break;  // lopsided opening
                first = false;

                winning = std::abs(r.score) >= 1800 ? winning + 1 : 0;
                drawish = std::abs(r.score) <= 6 && keys.size() > 80 ? drawish + 1 : 0;
                if (winning >= 5 || is_mate_score(r.score)) {
                    white_result = (r.score > 0) == (pos.stm() == WHITE) ? 2 : 0;
                    break;
                }
                if (drawish >= 10) {
                    white_result = 1;
                    break;
                }
                // The network only has to judge quiet positions; captures and checks are left to the search.
                if (!pos.in_check() && !pos.is_noisy(r.best)) game.push_back(pack(pos, r.score, r.best));
                pos.make(r.best);
                keys.push_back(pos.key);
            }
            if (white_result < 0) continue;
            for (Sample& s : game) s.result = u8(s.stm == WHITE ? white_result : 2 - white_result);

            std::lock_guard guard(lock);
            fwrite(game.data(), sizeof(Sample), game.size(), out);
            written += game.size();
            results[white_result]++;
            if (++games % 2000 == 0) {
                printf("%llu games, %llu positions, %.0f per second\n", (unsigned long long)games.load(), (unsigned long long)written.load(), written / seconds());
                fflush(stdout);
            }
        }
    };
    std::vector<std::thread> pool;
    for (int i = 0; i < opt.threads; i++) pool.emplace_back(run, i);
    for (auto& t : pool) t.join();
    fclose(out);
    printf("done: %llu games (white won %llu, drew %llu, lost %llu), %llu positions in %.0fs\n", (unsigned long long)games.load(), (unsigned long long)results[2].load(),
           (unsigned long long)results[1].load(), (unsigned long long)results[0].load(), (unsigned long long)written.load(), seconds());
    return 0;
}
