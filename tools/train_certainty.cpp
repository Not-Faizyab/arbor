// Trains src/certainty.h on recorded searches, and measures how well it predicts their outcomes.
//
// usage: train_certainty data=records.bin test=other.bin out=nets/arbor.certainty [epochs=12] [use=all|lead|hash|doubt] [threads=4]
//   use=lead   only depth and the evaluation's distance from the bar, as ordinary pruning rules do
//   use=hash   also earlier shallower results and the other plain facts
//   use=doubt  also the predicted error
//   use=all    also the evaluation network's last layers
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "../src/certainty.h"

using namespace certainty;

static std::vector<Record> read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) { fprintf(stderr, "cannot read %s\n", path.c_str()); exit(1); }
    std::vector<Record> v(size_t(in.tellg()) / sizeof(Record));
    in.seekg(0);
    in.read((char*)v.data(), std::streamsize(v.size() * sizeof(Record)));
    return v;
}

constexpr size_t SIZE = sizeof(Network) / 4;
struct Grad { alignas(64) float x[SIZE]; };

// One example forwards and backwards; returns its log loss.
static float learn(const Network& n, Network& g, const Record& r) {
    float h1[H1], h2[H2];
    std::memcpy(h1, n.b1, sizeof h1);
    for (int i = 0; i < INPUTS; i++) if (r.in[i] != 0) for (int k = 0; k < H1; k++) h1[k] += r.in[i] * n.w1[i][k];
    std::memcpy(h2, n.b2, sizeof h2);
    for (int i = 0; i < H1; i++) if (h1[i] > 0) for (int k = 0; k < H2; k++) h2[k] += h1[i] * n.w2[i][k];
    float z = n.b3;
    for (int k = 0; k < H2; k++) if (h2[k] > 0) z += h2[k] * n.w3[k];
    const float p = 1 / (1 + std::exp(-z)), d = p - float(r.reached);
    g.b3 += d;
    float d2[H2] = {}, d1[H1] = {};
    for (int k = 0; k < H2; k++) if (h2[k] > 0) g.w3[k] += d * h2[k], d2[k] = d * n.w3[k], g.b2[k] += d2[k];
    for (int i = 0; i < H1; i++) {
        if (h1[i] <= 0) continue;
        float s = 0;
        for (int k = 0; k < H2; k++) g.w2[i][k] += h1[i] * d2[k], s += d2[k] * n.w2[i][k];
        d1[i] = s, g.b1[i] += s;
    }
    for (int i = 0; i < INPUTS; i++) if (r.in[i] != 0) for (int k = 0; k < H1; k++) g.w1[i][k] += r.in[i] * d1[k];
    return r.reached ? std::log(1 + std::exp(-z)) : std::log(1 + std::exp(z));
}

int main(int argc, char** argv) {
    std::map<std::string, std::string> args = {{"data", ""}, {"test", ""}, {"out", ""}, {"epochs", "12"}, {"use", "all"}, {"threads", "4"}, {"lr", "0.002"}};
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        size_t eq = a.find('=');
        if (eq == std::string::npos || !args.count(a.substr(0, eq))) return fprintf(stderr, "unknown argument %s\n", argv[i]), 1;
        args[a.substr(0, eq)] = a.substr(eq + 1);
    }
    std::vector<Record> data = read_file(args["data"]), test = read_file(args["test"]);
    const std::string use = args["use"];
    auto blank = [&](std::vector<Record>& v) {
        for (Record& r : v) {
            if (use != "all") std::fill(r.in + SCALARS, r.in + INPUTS, 0.0f);
            if (use == "lead" || use == "hash") r.in[6] = r.in[19] = 0;
            if (use == "lead") for (int i = 8; i < SCALARS; i++) r.in[i] = 0;
        }
    };
    blank(data), blank(test);
    const int threads = std::stoi(args["threads"]), epochs = std::stoi(args["epochs"]);
    Rng rng(1);
    auto n = std::make_unique<Network>(), m = std::make_unique<Network>(), v = std::make_unique<Network>();
    std::memset((void*)n.get(), 0, sizeof *n), std::memset((void*)m.get(), 0, sizeof *m), std::memset((void*)v.get(), 0, sizeof *v);
    auto uniform = [&](float r) { return (float(rng.next() >> 40) / float(1 << 24) * 2 - 1) * r; };
    for (auto& row : n->w1) for (float& x : row) x = uniform(0.25f);
    for (auto& row : n->w2) for (float& x : row) x = uniform(0.3f);
    for (float& x : n->w3) x = uniform(0.3f);
    std::vector<std::unique_ptr<Network>> g;
    for (int t = 0; t < threads; t++) g.push_back(std::make_unique<Network>()), std::memset((void*)g[t].get(), 0, sizeof(Network));

    constexpr int BATCH = 2048;
    const float steps = float(epochs) * float(data.size() / BATCH);
    int step = 0;
    for (int epoch = 0; epoch < epochs; epoch++) {
        for (size_t i = data.size(); i > 1; i--) std::swap(data[i - 1], data[size_t((unsigned __int128)rng.next() * i >> 64)]);
        for (size_t at = 0; at + BATCH <= data.size(); at += BATCH) {
            std::vector<std::thread> pool;
            for (int t = 0; t < threads; t++) pool.emplace_back([&, t] { for (int i = t; i < BATCH; i += threads) learn(*n, *g[t], data[at + i]); });
            for (auto& t : pool) t.join();
            step++;
            const float lr = std::stof(args["lr"]) * 0.5f * (1 + std::cos(3.14159f * float(step) / steps)) + 1e-5f;
            const float c1 = 1 / (1 - std::pow(0.9f, float(step))), c2 = 1 / (1 - std::pow(0.999f, float(step)));
            float *w = (float*)n.get(), *mm = (float*)m.get(), *vv = (float*)v.get();
            for (size_t i = 0; i < SIZE; i++) {
                float x = 0;
                for (auto& q : g) x += ((float*)q.get())[i], ((float*)q.get())[i] = 0;
                x /= BATCH;
                mm[i] = 0.9f * mm[i] + 0.1f * x, vv[i] = 0.999f * vv[i] + 0.001f * x * x;
                w[i] -= lr * (mm[i] * c1 / (std::sqrt(vv[i] * c2) + 1e-8f) + 0.003f * w[i]);
            }
        }
    }

    // How good are the predictions on searches from games it never saw?
    struct Band { size_t n = 0; double loss = 0, prior = 0; size_t sure = 0, sure_wrong = 0, rule = 0, rule_wrong = 0; };
    Band bands[5];
    double reach[5] = {};
    auto band_of = [](int d) { return d <= 2 ? 0 : d <= 4 ? 1 : d <= 7 ? 2 : d <= 10 ? 3 : 4; };
    std::vector<float> z(test.size());
    for (size_t i = 0; i < test.size(); i++) z[i] = log_odds(*n, test[i].in), reach[band_of(test[i].depth)] += test[i].reached, bands[band_of(test[i].depth)].n++;
    std::vector<std::pair<float, u8>> calibration;
    for (size_t i = 0; i < test.size(); i++) {
        const Record& r = test[i];
        Band& b = bands[band_of(r.depth)];
        const double rate = reach[band_of(r.depth)] / double(b.n);
        b.loss += r.reached ? std::log(1 + std::exp(-z[i])) : std::log(1 + std::exp(z[i]));
        b.prior -= r.reached ? std::log(rate) : std::log(1 - rate);
        if (std::fabs(z[i]) > 3.9f) b.sure++, b.sure_wrong += (z[i] > 0) != bool(r.reached);  // 98% sure
        if (r.pruned) b.rule++, b.rule_wrong += (r.pruned == 1) != bool(r.reached);
        calibration.push_back({z[i], r.reached});
    }
    printf("use=%s, trained on %zu searches, tested on %zu\n", use.c_str(), data.size(), test.size());
    const char* names[5] = {"1-2", "3-4", "5-7", "8-10", "11-16"};
    puts("  depth   count   log loss (knowing nothing)   98% sure: share, wrong    today's node rules: share, wrong");
    for (int k = 0; k < 5; k++) {
        const Band& b = bands[k];
        if (b.n) printf("  %-6s %6zu     %.4f (%.4f)             %5.1f%%  %4.1f%%                %5.1f%%  %4.1f%%\n", names[k], b.n, b.loss / b.n, b.prior / b.n, 100.0 * b.sure / b.n, b.sure ? 100.0 * b.sure_wrong / b.sure : 0,
                        100.0 * b.rule / b.n, b.rule ? 100.0 * b.rule_wrong / b.rule : 0);
    }
    std::sort(calibration.begin(), calibration.end());
    printf("  calibration, predicted / actual:");
    for (int k = 0; k < 10; k++) {
        double a = 0, c = 0;
        const size_t q = calibration.size() / 10;
        for (size_t i = k * q; i < (k + 1) * q; i++) a += 1 / (1 + std::exp(-calibration[i].first)), c += calibration[i].second;
        printf(" %.0f/%.0f", 100 * a / q, 100 * c / q);
    }
    puts(" %");
    if (args["out"].empty()) return 0;
    std::ofstream out(args["out"], std::ios::binary);
    out.write((const char*)&MAGIC, sizeof MAGIC);
    out.write((const char*)n.get(), sizeof *n);
}
