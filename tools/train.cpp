// Trains the evaluation network on self-play samples, on the CPU, with no outside libraries.
//
// usage: train out=nets/new.net data=a.bin,b.bin [epochs=20] [batch=16384] [lr=0.001] [wdl=0] [threads=4] [decay=0.01] [init=old.net] [seed=1]
//
// The target mixes the search score with the final result: (1 - wdl) * sigmoid(score / 400) + wdl * result.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "../src/datagen.h"
#include "../src/nnue.h"

using namespace nnue;

namespace {

constexpr int N = HIDDEN;
constexpr float OUT_LIMIT = 127.0f / QB;  // the engine needs output weights to fit in 8 bits
constexpr float FT_LIMIT = 1.98f;

// Parameters, gradients and Adam moments all have this shape.
struct Params {
    alignas(64) float feature[INPUTS][N];
    alignas(64) float feature_bias[N];
    alignas(64) float output[BUCKETS][2 * N];
    alignas(64) float output_bias[BUCKETS];
    float* flat() { return &feature[0][0]; }
    static constexpr size_t SIZE = size_t(INPUTS) * N + N + BUCKETS * 2 * N + BUCKETS;
};
static_assert(offsetof(Params, output_bias) == (Params::SIZE - BUCKETS) * sizeof(float), "Params must be contiguous");

struct Decoded {
    int count, bucket;
    u16 active[2][32];  // features seen by the side to move, then by the other side
    float target;
};

void decode(const Sample& s, Decoded& d, float wdl) {
    Piece pc[32];
    Square sq[32];
    int n = 0, king_file[2] = {0, 0};
    for (u64 b = s.occ; b; n++) {
        sq[n] = pop_lsb(b);
        pc[n] = (s.pieces[n / 2] >> (4 * (n & 1))) & 15;
        if (type_of(pc[n]) == KING) king_file[color_of(pc[n])] = file_of(sq[n]);
    }
    d.count = n;
    d.bucket = output_bucket(n);
    for (int side = 0; side < 2; side++) {
        Color view = Color(s.stm ^ side);
        for (int i = 0; i < n; i++) d.active[side][i] = u16(feature_index(view, pc[i], sq[i], king_file[view] > 3));
    }
    d.target = (1 - wdl) / (1 + std::exp(-s.score / 400.0f)) + wdl * s.result * 0.5f;
}

// Forward pass, and backward pass into `g` when given. Returns the squared error.
float process(const Params& p, Params* g, const Decoded& d) {
    alignas(64) float acc[2][N], act[2][N], slope[2][N];
    float out = p.output_bias[d.bucket];
    for (int side = 0; side < 2; side++) {
        float* a = acc[side];
        std::memcpy(a, p.feature_bias, sizeof acc[side]);
        for (int i = 0; i < d.count; i++) {
            const float* w = p.feature[d.active[side][i]];
            for (int j = 0; j < N; j++) a[j] += w[j];
        }
        const float* w = p.output[d.bucket] + side * N;
        float sum = 0;
        for (int j = 0; j < N; j++) {
            float c = std::min(std::max(a[j], 0.0f), 1.0f);
            act[side][j] = c * c;
            slope[side][j] = a[j] > 0 && a[j] < 1 ? 2 * c : 0;
            sum += act[side][j] * w[j];
        }
        out += sum;
    }
    const float guess = 1 / (1 + std::exp(-out)), err = guess - d.target;
    if (!g) return err * err;

    const float grad = 2 * err * guess * (1 - guess);
    g->output_bias[d.bucket] += grad;
    for (int side = 0; side < 2; side++) {
        const float* w = p.output[d.bucket] + side * N;
        float* gw = g->output[d.bucket] + side * N;
        alignas(64) float back[N];
        for (int j = 0; j < N; j++) {
            gw[j] += grad * act[side][j];
            back[j] = grad * w[j] * slope[side][j];
        }
        for (int j = 0; j < N; j++) g->feature_bias[j] += back[j];
        for (int i = 0; i < d.count; i++) {
            float* gf = g->feature[d.active[side][i]];
            for (int j = 0; j < N; j++) gf[j] += back[j];
        }
    }
    return err * err;
}

void save(const Params& p, const std::string& path) {
    auto net = std::make_unique<Network>();
    auto quantise = [](float x, float scale, float top) { return int(std::lround(std::clamp(x * scale, -top, top))); };
    for (int i = 0; i < INPUTS; i++)
        for (int j = 0; j < N; j++) net->feature[i][j] = i16(quantise(p.feature[i][j], QA, 32000));
    for (int j = 0; j < N; j++) net->feature_bias[j] = i16(quantise(p.feature_bias[j], QA, 32000));
    for (int b = 0; b < BUCKETS; b++) {
        for (int j = 0; j < 2 * N; j++) net->output[b][j] = i16(quantise(p.output[b][j], QB, 127));
        net->output_bias[b] = quantise(p.output_bias[b], QA * QB, 1e9f);
    }
    std::ofstream out(path + ".bin.tmp", std::ios::binary);
    u32 head[2] = {MAGIC, u32(HIDDEN)};
    out.write((const char*)head, sizeof head);
    out.write((const char*)net->feature, sizeof net->feature);
    out.write((const char*)net->feature_bias, sizeof net->feature_bias);
    out.write((const char*)net->output, sizeof net->output);
    out.write((const char*)net->output_bias, sizeof net->output_bias);
    out.close();
    std::rename((path + ".bin.tmp").c_str(), path.c_str());
}

bool load_net(Params& p, const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    u32 head[2] = {};
    in.read((char*)head, sizeof head);
    if (!in || head[0] != MAGIC || head[1] != u32(HIDDEN)) return false;
    auto net = std::make_unique<Network>();
    in.read((char*)net->feature, sizeof net->feature);
    in.read((char*)net->feature_bias, sizeof net->feature_bias);
    in.read((char*)net->output, sizeof net->output);
    in.read((char*)net->output_bias, sizeof net->output_bias);
    if (!in) return false;
    for (int i = 0; i < INPUTS; i++)
        for (int j = 0; j < N; j++) p.feature[i][j] = float(net->feature[i][j]) / QA;
    for (int j = 0; j < N; j++) p.feature_bias[j] = float(net->feature_bias[j]) / QA;
    for (int b = 0; b < BUCKETS; b++) {
        for (int j = 0; j < 2 * N; j++) p.output[b][j] = float(net->output[b][j]) / QB;
        p.output_bias[b] = float(net->output_bias[b]) / (QA * QB);
    }
    return true;
}

std::vector<Sample> read_samples(const std::string& paths) {
    std::vector<Sample> all;
    for (size_t at = 0; at < paths.size();) {
        size_t comma = std::min(paths.find(',', at), paths.size());
        std::string path = paths.substr(at, comma - at);
        at = comma + 1;
        std::ifstream in(path, std::ios::binary | std::ios::ate);
        if (!in) {
            fprintf(stderr, "cannot read %s\n", path.c_str());
            exit(1);
        }
        size_t n = size_t(in.tellg()) / sizeof(Sample), old = all.size();
        in.seekg(0);
        all.resize(old + n);
        in.read((char*)(all.data() + old), std::streamsize(n * sizeof(Sample)));
        printf("%s: %zu positions\n", path.c_str(), n);
    }
    return all;
}

}  // namespace

int main(int argc, char** argv) {
    std::map<std::string, std::string> args = {{"epochs", "20"}, {"batch", "16384"}, {"lr", "0.001"}, {"wdl", "0"}, {"threads", "4"}, {"seed", "1"}, {"decay", "0.01"}, {"init", ""}, {"out", ""}, {"data", ""}};
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        size_t eq = a.find('=');
        if (eq == std::string::npos || !args.count(a.substr(0, eq))) return fprintf(stderr, "unknown argument %s\n", argv[i]), 1;
        args[a.substr(0, eq)] = a.substr(eq + 1);
    }
    if (args["out"].empty() || args["data"].empty()) return fputs("usage: train out=FILE data=A,B [epochs= batch= lr= wdl= threads= init= seed=]\n", stderr), 1;
    const int epochs = std::stoi(args["epochs"]), batch = std::stoi(args["batch"]), threads = std::stoi(args["threads"]);
    const float lr0 = std::stof(args["lr"]), wdl = std::stof(args["wdl"]), decay = std::stof(args["decay"]);
    Rng rng(std::stoull(args["seed"]));

    std::vector<Sample> data = read_samples(args["data"]);
    // Hold out whole blocks of consecutive positions, so that validation games are not also trained on.
    std::vector<Sample> held;
    {
        std::vector<Sample> kept;
        kept.reserve(data.size());
        constexpr size_t BLOCK = 4096;
        for (size_t i = 0; i < data.size(); i += BLOCK) {
            size_t end = std::min(data.size(), i + BLOCK);
            auto& to = (i / BLOCK) % 40 == 7 ? held : kept;
            to.insert(to.end(), data.begin() + i, data.begin() + end);
        }
        data.swap(kept);
    }
    for (size_t i = data.size(); i > 1; i--) std::swap(data[i - 1], data[size_t((unsigned __int128)rng.next() * i >> 64)]);
    printf("training on %zu, validating on %zu\n", data.size(), held.size());

    auto p = std::make_unique<Params>(), m = std::make_unique<Params>(), v = std::make_unique<Params>();
    std::memset(m.get(), 0, sizeof *m);
    std::memset(v.get(), 0, sizeof *v);
    std::memset(p.get(), 0, sizeof *p);
    auto uniform = [&](float r) { return (float(rng.next() >> 40) / float(1 << 24) * 2 - 1) * r; };
    for (auto& row : p->feature) for (float& x : row) x = uniform(0.06f);
    for (float& x : p->feature_bias) x = 0.2f + uniform(0.1f);
    for (auto& row : p->output) for (float& x : row) x = uniform(0.06f);
    if (!args["init"].empty() && !load_net(*p, args["init"])) return fprintf(stderr, "cannot load %s\n", args["init"].c_str()), 1;

    std::vector<std::unique_ptr<Params>> grads;
    for (int t = 0; t < threads; t++) grads.push_back(std::make_unique<Params>());
    std::vector<double> loss(threads);

    auto parallel = [&](auto&& f) {
        std::vector<std::thread> pool;
        for (int t = 1; t < threads; t++) pool.emplace_back(f, t);
        f(0);
        for (auto& t : pool) t.join();
    };
    // Measured against the search score alone, so that runs with different `wdl` can be compared.
    auto validate = [&] {
        parallel([&](int t) {
            double sum = 0;
            Decoded d;
            for (size_t i = t; i < held.size(); i += threads) decode(held[i], d, 0), sum += process(*p, nullptr, d);
            loss[t] = sum;
        });
        double sum = 0;
        for (double x : loss) sum += x;
        return sum / std::max<size_t>(held.size(), 1);
    };

    const size_t steps = data.size() / batch, total = steps * epochs;
    if (!steps) return fputs("not enough data for one batch\n", stderr), 1;
    size_t step = 0;
    auto t0 = std::chrono::steady_clock::now();
    printf("before training: validation %.6f\n", validate());

    for (int epoch = 1; epoch <= epochs; epoch++) {
        if (epoch > 1)
            for (size_t i = data.size(); i > 1; i--) std::swap(data[i - 1], data[size_t((unsigned __int128)rng.next() * i >> 64)]);
        double sum = 0;
        for (size_t b = 0; b < steps; b++) {
            step++;
            const Sample* first = data.data() + b * batch;
            // Warm up briefly, then follow a cosine down to 1% of the starting rate.
            const float progress = float(step) / float(total), warm = std::min(1.0f, float(step) / 200);
            const float lr = lr0 * warm * (0.01f + 0.99f * 0.5f * (1 + std::cos(progress * 3.14159265f)));
            const float b1 = 0.9f, b2 = 0.999f;
            const float c1 = 1 / (1 - std::pow(b1, float(step))), c2 = 1 / (1 - std::pow(b2, float(step)));
            parallel([&](int t) {
                std::memset(grads[t].get(), 0, sizeof(Params));
                double s = 0;
                Decoded d;
                for (int i = t; i < batch; i += threads) decode(first[i], d, wdl), s += process(*p, grads[t].get(), d);
                loss[t] = s;
            });
            parallel([&](int t) {
                const size_t from = Params::SIZE * t / threads / 16 * 16, to = t + 1 == threads ? Params::SIZE : Params::SIZE * (t + 1) / threads / 16 * 16;
                float *w = p->flat(), *mm = m->flat(), *vv = v->flat();
                std::vector<const float*> g;
                for (auto& x : grads) g.push_back(x->flat());
                const size_t out_from = size_t(INPUTS) * N + N;
                for (size_t i = from; i < to; i++) {
                    float x = 0;
                    for (int k = 0; k < threads; k++) x += g[k][i];
                    x /= batch;
                    mm[i] = b1 * mm[i] + (1 - b1) * x;
                    vv[i] = b2 * vv[i] + (1 - b2) * x * x;
                    w[i] -= lr * (mm[i] * c1 / (std::sqrt(vv[i] * c2) + 1e-8f) + decay * w[i]);
                }
                for (size_t i = from; i < to; i++) {
                    float top = i < out_from ? FT_LIMIT : i < Params::SIZE - BUCKETS ? OUT_LIMIT : 1e9f;
                    w[i] = std::min(std::max(w[i], -top), top);
                }
            });
            for (double x : loss) sum += x;
        }
        double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        printf("epoch %d: training %.6f validation %.6f, %.0fk positions/s\n", epoch, sum / double(steps * batch), validate(), double(step) * batch / s / 1000);
        fflush(stdout);
        save(*p, args["out"]);
    }
}
