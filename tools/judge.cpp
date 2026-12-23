// Measures how well the search judges positions of known value, at a fixed cost, and compares settings.
//
// Tuning by self-play learns one noisy result from each game. This learns something from every single search: how far
// its score is from the position's known value. Settings are compared on the same positions, so differences of well
// under one percent show up in seconds.
//
// usage: judge samples=FILE [positions=4000] [sizes=400,2500,15000] [threads=4] [skip=0] [CHANGE ...]
//   samples are labelled positions as written by tools/convert.cpp; each CHANGE is name=value[,name=value...] from
//   src/params.h. Must be built with -DARBOR_TUNE.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "../src/datagen.h"
#include "../src/eval.h"
#include "../src/search.h"

static double value_of(double cp) { return 2 / (1 + std::exp(-std::clamp(cp, -4000.0, 4000.0) / 400)) - 1; }

static bool rebuild(const Sample& s, Position& out) {
    char board[64] = {};
    int n = 0;
    for (u64 b = s.occ; b; n++) board[pop_lsb(b)] = "PpNnBbRrQqKk"[(s.pieces[n / 2] >> (4 * (n & 1))) & 15];
    std::string fen;
    for (int r = 7; r >= 0; r--) {
        int gap = 0;
        for (int f = 0; f < 8; f++) {
            const char c = board[r * 8 + f];
            if (!c) { gap++; continue; }
            if (gap) fen += char('0' + gap), gap = 0;
            fen += c;
        }
        if (gap) fen += char('0' + gap);
        if (r) fen += '/';
    }
    auto p = Position::from_fen(fen + (s.stm ? " b KQkq - 0 1" : " w KQkq - 0 1"));
    if (p) out = *p;
    return bool(p);
}

int main(int argc, char** argv) {
    std::map<std::string, std::string> args = {{"samples", ""}, {"positions", "4000"}, {"sizes", "400,2500,15000"}, {"threads", "4"}, {"skip", "0"}, {"net", "nets/arbor.net"}, {"policy", "nets/arbor.policy"}, {"certainty", "none"}, {"by", "nodes"}};
    std::vector<std::string> changes{""};
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        size_t eq = a.find('=');
        if (eq != std::string::npos && args.count(a.substr(0, eq))) args[a.substr(0, eq)] = a.substr(eq + 1);
        else changes.push_back(a);
    }
    init_bitboards(), init_eval();
    if (!nnue::load(args["net"]) || !policy::load(args["policy"]) || !certainty::load(args["certainty"])) return fputs("cannot load the networks\n", stderr), 1;

    std::vector<SearchParams> settings;
    for (const std::string& c : changes) {
        SearchParams p;
        for (size_t at = 0; at < c.size();) {
            const size_t comma = std::min(c.find(',', at), c.size()), eq = c.find('=', at);
            const std::string name = c.substr(at, eq - at);
            const int v = std::stoi(c.substr(eq + 1, comma - eq - 1));
            bool known = false;
#define X(field, start, low, high) if (name == #field) p.field = v, known = true;
            ARBOR_PARAMS(X)
#undef X
            if (!known) return fprintf(stderr, "unknown setting %s\n", name.c_str()), 1;
            at = comma + 1;
        }
        settings.push_back(p);
    }
    std::vector<u64> sizes;
    for (size_t at = 0; at < args["sizes"].size();) {
        const size_t comma = std::min(args["sizes"].find(',', at), args["sizes"].size());
        sizes.push_back(std::stoull(args["sizes"].substr(at, comma - at)));
        at = comma + 1;
    }
    const size_t want = std::stoull(args["positions"]);
    std::ifstream in(args["samples"], std::ios::binary);
    in.seekg(std::streamoff(std::stoull(args["skip"]) * sizeof(Sample)));
    std::vector<Position> positions;
    std::vector<double> truth;
    for (Sample s; positions.size() < want && in.read((char*)&s, sizeof s);) {
        Position p;
        const double cp = s.score * 400.0 / 330;
        if (std::fabs(cp) < 1200 && rebuild(s, p)) positions.push_back(p), truth.push_back(value_of(cp));
    }

    // error[setting][size][position]
    std::vector<std::vector<std::vector<float>>> error(settings.size(), std::vector<std::vector<float>>(sizes.size(), std::vector<float>(positions.size()))), bias = error;
    std::vector<std::vector<double>> cost(settings.size(), std::vector<double>(sizes.size()));
    std::mutex lock;
    std::atomic<size_t> next{0};
    std::vector<std::thread> pool;
    for (int t = 0; t < std::stoi(args["threads"]); t++)
        pool.emplace_back([&] {
            Shared shared(4);
            auto worker = std::make_unique<Worker>(shared, 0);
            worker->quiet = true;
            for (size_t i; (i = next++) < positions.size();)
                for (size_t k = 0; k < settings.size(); k++) {
                    worker->set_params(settings[k]);
                    for (size_t z = 0; z < sizes.size(); z++) {
                        shared.tt.clear();
                        worker->clear();
                        Limits l;
                        if (args["by"] == "depth") l.depth = int(sizes[z]);
                        else l.nodes = sizes[z];
                        shared.begin(l, positions[i].stm(), 0);
                        const double off = value_of(worker->think(positions[i], {positions[i].key}).score) - truth[i];
                        error[k][z][i] = float(off * off), bias[k][z][i] = float(off);
                        std::lock_guard guard(lock);
                        cost[k][z] += double(worker->nodes());
                    }
                }
        });
    for (auto& t : pool) t.join();

    printf("%zu positions; typical error of a search (1 = a full win), and the change from the first line\n", positions.size());
    for (size_t k = 0; k < settings.size(); k++) {
        printf("%-44s", k ? changes[k].c_str() : "as it is");
        double total = 0, total_var = 0;
        for (size_t z = 0; z < sizes.size(); z++) {
            double sum = 0, base = 0, d = 0, dd = 0, b = 0;
            for (size_t i = 0; i < positions.size(); i++) {
                const double x = error[k][z][i], y = error[0][z][i];
                sum += x, base += y, d += x - y, dd += (x - y) * (x - y), b += bias[k][z][i];
            }
            const double n = double(positions.size()), change = 100 * d / base / 2, spread = 100 * std::sqrt(std::max(0.0, dd / n - d / n * d / n) / n) / (base / n) / 2;
            total += change, total_var += spread * spread;
            if (k) printf(" | %.4f %+5.1f%%+-%.1f", std::sqrt(sum / n), change, spread);
            else printf(" | %.4f (bias %+.3f)", std::sqrt(sum / n), b / n);
            if (args["by"] == "depth") printf(" %.0fn", cost[k][z] / n);
        }
        if (k) printf(" | all %+.1f%% +-%.1f", total / double(sizes.size()), std::sqrt(total_var) / double(sizes.size()));
        puts("");
    }
}
