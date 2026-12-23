// Tunes the numbers in src/params.h by self-play (simultaneous perturbation, SPSA).
//
// Each step moves every parameter a little in a random direction, plays a pair of games between that version and
// its mirror image, and shifts all parameters towards the winner. No single step means much; the drift does.
//
// usage: tune out=data/tune.txt [net=nets/arbor.net] [policy=nets/arbor.policy] [pairs=20000] [nodes=5000] [threads=4] [seed=1] [resume=1] [only=name,name...]
//   resume=1 starts from the values in `out`; only= tunes just the settings named.
//
// Steps are large at first and small at the end, and the result is the average over the last 40% of the run, because
// with this many settings and so few games the last value alone would carry a lot of chance
// Must be built with -DARBOR_TUNE.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "../src/eval.h"
#include "../src/search.h"

struct Knob {
    const char* name;
    int SearchParams::*field;
    double value, low, high, step, sum = 0;
};

static std::vector<Knob> knobs() {
    std::vector<Knob> k;
#define X(name, start, low, high) k.push_back({#name, &SearchParams::name, double(start), double(low), double(high), std::max(1.0, (high - (low)) / 20.0)});
    ARBOR_PARAMS(X)
#undef X
    // Games here are played at equal nodes, which cannot see that using the predictor more often costs time.
    for (Knob& x : k) if (std::string(x.name) == "policy_depth") x.step = 0;
    return k;
}

struct Player {
    Shared shared{8};
    Worker worker{shared, 0};
    void fresh(const SearchParams& p) {
        worker.quiet = true;
        worker.set_params(p);
        worker.clear();
        shared.tt.clear();
    }
};

// Plays from `pos`; returns the result for White: 1, 0 or -1.
static int play(Player& white, Player& black, Position pos, std::vector<u64> keys, u64 nodes) {
    Limits limits;
    limits.nodes = nodes;
    int winning = 0, drawish = 0;
    while (true) {
        MoveList list;
        generate<ALL>(pos, list);
        if (!list.size) return !pos.in_check() ? 0 : pos.stm() == WHITE ? -1 : 1;
        int repeats = 0;
        for (u64 k : keys) repeats += k == pos.key;
        if (pos.rule50 >= 100 || repeats >= 3 || pos.insufficient_material() || keys.size() > 500) return 0;
        Player& p = pos.stm() == WHITE ? white : black;
        p.shared.begin(limits, pos.stm(), 0);
        const SearchResult r = p.worker.think(pos, keys);
        const int score = pos.stm() == WHITE ? r.score : -r.score;
        winning = score > 700 ? std::max(1, winning + 1) : score < -700 ? std::min(-1, winning - 1) : 0;
        drawish = std::abs(score) < 8 && keys.size() > 70 ? drawish + 1 : 0;
        if (std::abs(winning) >= 6) return winning > 0 ? 1 : -1;
        if (drawish >= 10) return 0;
        pos.make(r.best);
        keys.push_back(pos.key);
    }
}

int main(int argc, char** argv) {
    std::map<std::string, std::string> args = {{"out", ""}, {"net", "nets/arbor.net"}, {"policy", "nets/arbor.policy"}, {"pairs", "20000"}, {"nodes", "5000"}, {"threads", "4"}, {"seed", "1"}, {"resume", "0"}, {"only", ""}};
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        size_t eq = a.find('=');
        if (eq == std::string::npos || !args.count(a.substr(0, eq))) return fprintf(stderr, "unknown argument %s\n", argv[i]), 1;
        args[a.substr(0, eq)] = a.substr(eq + 1);
    }
    if (args["out"].empty()) return fputs("usage: tune out=FILE [net= pairs= nodes= threads= seed= rate= resume=]\n", stderr), 1;
    init_bitboards();
    init_eval();
    if (!nnue::load(args["net"])) return fprintf(stderr, "cannot load %s\n", args["net"].c_str()), 1;
    if (!policy::load(args["policy"])) return fprintf(stderr, "cannot load %s\n", args["policy"].c_str()), 1;
    const int total = std::stoi(args["pairs"]), threads = std::stoi(args["threads"]);
    const u64 nodes = std::stoull(args["nodes"]);

    std::vector<Knob> k = knobs();
    if (args["resume"] == "1") {
        std::ifstream in(args["out"]);
        std::string name;
        double value;
        while (in >> name >> value) for (Knob& x : k) if (name == x.name) x.value = value;
    }
    if (!args["only"].empty())
        for (Knob& x : k) if (("," + args["only"] + ",").find("," + std::string(x.name) + ",") == std::string::npos) x.step = 0;
    int averaged = 0;
    auto settled = [&](const Knob& x) { return averaged ? x.sum / averaged : x.value; };
    std::mutex lock;
    int begun = 0, finished = 0, wins = 0, losses = 0;
    const auto t0 = std::chrono::steady_clock::now();

    auto save = [&] {
        std::ofstream out(args["out"]);
        for (Knob& x : k) out << x.name << ' ' << settled(x) << '\n';
    };
    auto run = [&](int id) {
        Rng rng(std::stoull(args["seed"]) * 15485863 + id);
        for (int i = 0; i < 4; i++) rng.next();
        auto a = std::make_unique<Player>(), b = std::make_unique<Player>();
        while (true) {
            // An opening that is unbalanced but not decided, so that small differences show.
            Position pos = *Position::from_fen(Position::START_FEN);
            std::vector<u64> keys{pos.key};
            bool ok = true;
            for (int i = 0; i < 8 && ok; i++) {
                MoveList list;
                generate<ALL>(pos, list);
                if (!(ok = list.size)) break;
                pos.make(list.moves[rng.below(list.size)]);
                keys.push_back(pos.key);
            }
            if (!ok) continue;
            a->fresh(SearchParams{});
            Limits probe;
            probe.nodes = 3000;
            a->shared.begin(probe, pos.stm(), 0);
            const SearchResult r = a->worker.think(pos, keys);
            if (!r.best || std::abs(r.score) < 40 || std::abs(r.score) > 160) continue;

            SearchParams up, down;
            std::vector<double> move(k.size());
            {
                std::lock_guard guard(lock);
                if (begun >= total) return;
                const double c = std::pow((begun + 1.0) / total, -0.101);  // wider steps at the start
                begun++;
                for (size_t i = 0; i < k.size(); i++) {
                    move[i] = k[i].step * c * (rng.next() & 1 ? 1 : -1);
                    // Round at random, so that small moves of small integers still average out right.
                    auto whole = [&](double v) { return int(std::floor(std::clamp(v, k[i].low, k[i].high) + rng.below(1 << 20) / double(1 << 20))); };
                    up.*k[i].field = whole(k[i].value + move[i]);
                    down.*k[i].field = whole(k[i].value - move[i]);
                }
            }
            a->fresh(up), b->fresh(down);
            int result = play(*a, *b, pos, keys, nodes);
            a->fresh(up), b->fresh(down);
            result -= play(*b, *a, pos, keys, nodes);

            std::lock_guard guard(lock);
            const double progress = double(finished) / total, gain = 0.030 * std::pow(0.27, progress);
            for (size_t i = 0; i < k.size(); i++) k[i].value = std::clamp(k[i].value + gain * result * move[i], k[i].low, k[i].high);
            if (progress >= 0.6) {
                averaged++;
                for (Knob& x : k) x.sum += x.value;
            }
            wins += result > 0, losses += result < 0;
            if (++finished % 500 == 0 || finished == total) {
                const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                printf("%d pairs, %.0f games a minute, %.0f min left, %.0f%% of pairs decided\n", finished, 120 * finished / s, (total - finished) * s / finished / 60, 100.0 * (wins + losses) / finished);
                fflush(stdout);
                save();
            }
        }
    };
    std::vector<std::thread> pool;
    for (int i = 0; i < threads; i++) pool.emplace_back(run, i);
    for (auto& t : pool) t.join();
    const std::vector<Knob> before = knobs();
    for (size_t i = 0; i < k.size(); i++) printf("%-18s %6.0f -> %6.0f  (%+.1f steps)\n", k[i].name, before[i].value, settled(k[i]), k[i].step ? (settled(k[i]) - before[i].value) / k[i].step : 0.0);
}
