// Trains the evaluation network on the CPU, with no outside libraries.
//
// usage: train out=nets/new.net data=a.bin,b.bin [val=held.bin] [million=100] [batch=16384] [lr=0.001] [wdl=0]
//              [scale=400] [threads=4] [decay=0.01] [init=old.net] [seed=1] [save=50]
//
// `million` is how many million positions to go through in total; files are visited in turn, each shuffled in
// memory, as often as needed. Without `val`, one block in forty of the first file is held out for validation.
// The target is (1 - wdl) * sigmoid(score / scale) + wdl * result.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <future>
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
constexpr float DENSE_LIMIT = 127.0f / QB;  // these weights must fit in 8 bits
constexpr float FT_LIMIT = 1.98f;

// Sixteen floats; the compiler splits it on machines without 512-bit registers.
typedef float V __attribute__((vector_size(64), may_alias));
typedef int Mask __attribute__((vector_size(64)));
constexpr int LANES = 16, WIDTH = N / LANES;
static_assert(N % LANES == 0);

// Parameters, gradients and Adam moments all have this shape.
struct Params {
    V feature[INPUTS][WIDTH];
    V feature_bias[WIDTH];
    V dense1[BUCKETS][L1][2 * WIDTH];
    V bias1[BUCKETS][L1 / LANES];
    V dense2[BUCKETS][2 * L1][L2 / LANES];
    V bias2[BUCKETS][L2 / LANES];
    V dense3[BUCKETS][L2 / LANES];
    float bias3[LANES];  // only the first BUCKETS are used
    static constexpr size_t FEATURES = size_t(INPUTS) * WIDTH + WIDTH;
    static constexpr size_t BOUNDED = FEATURES + BUCKETS * L1 * 2 * WIDTH;  // the integer part of the network
    static constexpr size_t BLOCKS = BOUNDED + BUCKETS * (L1 + 2 * L1 * L2 + L2 + L2) / LANES + 1;
    V* flat() { return &feature[0][0]; }
};
static_assert(sizeof(Params) == Params::BLOCKS * sizeof(V), "Params must be contiguous");
static_assert(BUCKETS <= LANES);

struct Decoded {
    int count, bucket;
    u16 active[2][32];  // features seen by the side to move, then by the other side
    float target;
};

float target_scale = 400;

void decode(const Sample& s, Decoded& d, float wdl) {
    Piece pc[32];
    Square sq[32], king[2] = {0, 0};
    int n = 0;
    for (u64 b = s.occ; b; n++) {
        sq[n] = pop_lsb(b);
        pc[n] = (s.pieces[n / 2] >> (4 * (n & 1))) & 15;
        if (type_of(pc[n]) == KING) king[color_of(pc[n])] = sq[n];
    }
    d.count = n;
    d.bucket = output_bucket(n);
    for (int side = 0; side < 2; side++) {
        const Color color = Color(s.stm ^ side);
        const View view(color, king[color]);
        for (int i = 0; i < n; i++) d.active[side][i] = u16(view.index(pc[i], sq[i]));
    }
    d.target = (1 - wdl) / (1 + std::exp(-s.score / target_scale)) + wdl * s.result * 0.5f;
}

float total(const V& v) {
    float t = 0;
    for (int i = 0; i < LANES; i++) t += v[i];
    return t;
}

// Forward pass, and backward pass into `g` when given, for M positions with the same output bucket.
// Doing several at once shares the cost of bringing the small layers' weights out of memory.
// Returns the sum of squared errors.
template <int M>
float process_group(const Params& p, Params* g, const Decoded* const* d) {
    const V zero = {}, one = zero + 1.0f;
    const int b = d[0]->bucket;
    constexpr int WIDE = 2 * WIDTH, PACK = 4;  // PACK neurons at a time keeps every running sum in a register
    static_assert(L1 % PACK == 0);
    V value[M][WIDE], squared[M][WIDE];
    for (int m = 0; m < M; m++)
        for (int side = 0; side < 2; side++) {
            const u16* active = d[m]->active[side];
            constexpr int GROUP = std::min(8, WIDTH);
            for (int at = 0; at < WIDTH; at += GROUP) {
                V acc[GROUP];
                for (int j = 0; j < GROUP; j++) acc[j] = p.feature_bias[at + j];
                for (int i = 0; i < d[m]->count; i++) {
                    const V* w = p.feature[active[i]] + at;
                    for (int j = 0; j < GROUP; j++) acc[j] += w[j];
                }
                for (int j = 0; j < GROUP; j++) {
                    V c = acc[j] > zero ? acc[j] : zero;
                    c = c < one ? c : one;
                    value[m][side * WIDTH + at + j] = c;
                    squared[m][side * WIDTH + at + j] = c * c;
                }
            }
        }

    float z1[M][L1], d1[M][L1];
    for (int k = 0; k < L1; k += PACK) {
        V sum[M][PACK] = {};
        for (int j = 0; j < WIDE; j++)
            for (int q = 0; q < PACK; q++) {
                const V w = p.dense1[b][k + q][j];
                for (int m = 0; m < M; m++) sum[m][q] += squared[m][j] * w;
            }
        for (int m = 0; m < M; m++)
            for (int q = 0; q < PACK; q++) z1[m][k + q] = total(sum[m][q]) + ((const float*)p.bias1[b])[k + q];
    }

    float loss = 0;
    constexpr int W2 = L2 / LANES;
    for (int m = 0; m < M; m++) {
        float a1[2 * L1];
        for (int k = 0; k < L1; k++) {
            a1[k] = std::min(std::max(z1[m][k], 0.0f), 1.0f);
            a1[L1 + k] = std::min(z1[m][k] * z1[m][k], 1.0f);
        }
        V z2[W2], c2[W2], last = zero;
        for (int k = 0; k < W2; k++) z2[k] = p.bias2[b][k];
        for (int i = 0; i < 2 * L1; i++)
            for (int k = 0; k < W2; k++) z2[k] += a1[i] * p.dense2[b][i][k];
        for (int k = 0; k < W2; k++) {
            c2[k] = z2[k] > zero ? z2[k] : zero;
            c2[k] = c2[k] < one ? c2[k] : one;
            last += c2[k] * c2[k] * p.dense3[b][k];
        }
        const float out = z1[m][0] + total(last) + p.bias3[b];
        const float guess = 1 / (1 + std::exp(-out)), err = guess - d[m]->target;
        loss += err * err;
        if (!g) continue;

        const float grad = 2 * err * guess * (1 - guess);
        g->bias3[b] += grad;
        V d2[W2];
        for (int k = 0; k < W2; k++) {
            g->dense3[b][k] += grad * c2[k] * c2[k];
            const Mask live = (c2[k] > zero) & (c2[k] < one);
            d2[k] = live ? 2.0f * grad * c2[k] * p.dense3[b][k] : zero;
            g->bias2[b][k] += d2[k];
        }
        float da[2 * L1];
        for (int i = 0; i < 2 * L1; i++) {
            V sum = zero;
            for (int k = 0; k < W2; k++) {
                g->dense2[b][i][k] += a1[i] * d2[k];
                sum += d2[k] * p.dense2[b][i][k];
            }
            da[i] = total(sum);
        }
        for (int k = 0; k < L1; k++) {
            const float z = z1[m][k];
            float x = k == 0 ? grad : 0;
            if (z > 0 && z < 1) x += da[k];
            if (z * z < 1) x += 2 * z * da[L1 + k];
            ((float*)g->bias1[b])[k] += x;
            d1[m][k] = x;
        }
    }
    if (!g) return loss;

    V back[M][WIDE] = {};
    for (int k = 0; k < L1; k += PACK)
        for (int j = 0; j < WIDE; j++)
            for (int q = 0; q < PACK; q++) {
                const V w = p.dense1[b][k + q][j];
                V sum = g->dense1[b][k + q][j];
                for (int m = 0; m < M; m++) {
                    sum += d1[m][k + q] * squared[m][j];
                    back[m][j] += d1[m][k + q] * w;
                }
                g->dense1[b][k + q][j] = sum;
            }
    for (int m = 0; m < M; m++)
        for (int side = 0; side < 2; side++) {
            V* from = back[m] + side * WIDTH;
            for (int j = 0; j < WIDTH; j++) {
                const V c = value[m][side * WIDTH + j];
                const Mask live = (c > zero) & (c < one);
                from[j] = live ? 2.0f * c * from[j] : zero;
                g->feature_bias[j] += from[j];
            }
            for (int i = 0; i < d[m]->count; i++) {
                V* gf = g->feature[d[m]->active[side][i]];
                for (int j = 0; j < WIDTH; j++) gf[j] += from[j];
            }
        }
    return loss;
}

float process(const Params& p, Params* g, const Decoded& d) {
    const Decoded* one = &d;
    return process_group<1>(p, g, &one);
}

// Runs every `stride`-th sample starting at `first`, grouped by output bucket.
double process_many(const Params& p, Params* g, const Sample* samples, size_t count, size_t first, size_t stride, float wdl) {
    constexpr int M = 4;
    static thread_local std::vector<Decoded> decoded(BUCKETS * M);
    int waiting[BUCKETS] = {};
    double loss = 0;
    for (size_t i = first; i < count; i += stride) {
        const int b = output_bucket(popcount(samples[i].occ));
        decode(samples[i], decoded[b * M + waiting[b]], wdl);
        if (++waiting[b] < M) continue;
        const Decoded* group[M];
        for (int m = 0; m < M; m++) group[m] = &decoded[b * M + m];
        loss += process_group<M>(p, g, group);
        waiting[b] = 0;
    }
    for (int b = 0; b < BUCKETS; b++)
        for (int m = 0; m < waiting[b]; m++) loss += process(p, g, decoded[b * M + m]);
    return loss;
}

bool save_net(Params& p, const std::string& path) {
    auto net = std::make_unique<Network>();
    auto quantise = [](float x, float scale, float top) { return int(std::lround(std::clamp(x * scale, -top, top))); };
    const float* from = (const float*)p.feature;
    i16* to = &net->feature[0][0];
    for (size_t i = 0; i < size_t(INPUTS) * N; i++) to[i] = i16(quantise(from[i], QA, 32000));
    for (int j = 0; j < N; j++) net->feature_bias[j] = i16(quantise(((const float*)p.feature_bias)[j], QA, 32000));
    for (int b = 0; b < BUCKETS; b++) {
        for (int k = 0; k < L1; k++)
            for (int j = 0; j < 2 * N; j++) net->dense1[b][j / 4][k * 4 + j % 4] = i8(quantise(((const float*)p.dense1[b][k])[j], QB, 127));
        net->bias3[b] = p.bias3[b];
    }
    std::memcpy(net->bias1, p.bias1, sizeof net->bias1);
    std::memcpy(net->dense2, p.dense2, sizeof net->dense2);
    std::memcpy(net->bias2, p.bias2, sizeof net->bias2);
    std::memcpy(net->dense3, p.dense3, sizeof net->dense3);
    return save(*net, path);
}

// Starts from an earlier network, either of this kind or a single-layer one, which fits in as it is.
bool load_net(Params& p, const std::string& path) {
    auto net = std::make_unique<Network>();
    if (read(*net, path)) {
        for (int b = 0; b < BUCKETS; b++) {
            for (int k = 0; k < L1; k++)
                for (int j = 0; j < 2 * N; j++) ((float*)p.dense1[b][k])[j] = float(net->dense1[b][j / 4][k * 4 + j % 4]) / QB;
            p.bias3[b] = net->bias3[b];
        }
        std::memcpy(p.bias1, net->bias1, sizeof net->bias1);
        std::memcpy(p.dense2, net->dense2, sizeof net->dense2);
        std::memcpy(p.bias2, net->bias2, sizeof net->bias2);
        std::memcpy(p.dense3, net->dense3, sizeof net->dense3);
    } else {
        constexpr u32 SINGLE_LAYER = 0x32425241;  // "ARB2"
        std::ifstream in(path, std::ios::binary);
        u32 head[3] = {};
        in.read((char*)head, sizeof head);
        if (!in || head[0] != SINGLE_LAYER || head[1] != u32(HIDDEN) || head[2] != u32(REGIONS)) return false;
        in.read((char*)net->feature, sizeof net->feature);
        in.read((char*)net->feature_bias, sizeof net->feature_bias);
        i16 output[2 * N];
        i32 bias;
        for (int b = 0; b < BUCKETS; b++) {
            in.read((char*)output, sizeof output);
            for (int j = 0; j < 2 * N; j++) ((float*)p.dense1[b][0])[j] = float(output[j]) / QB;
        }
        for (int b = 0; b < BUCKETS; b++) {
            in.read((char*)&bias, sizeof bias);
            ((float*)p.bias1[b])[0] = float(bias) / (QA * QB);
            p.bias3[b] = 0;
            for (int k = 0; k < L2 / LANES; k++) p.dense3[b][k] *= 0.0f;
        }
        if (!in) return false;
    }
    const i16* from = &net->feature[0][0];
    float* to = (float*)p.feature;
    for (size_t i = 0; i < size_t(INPUTS) * N; i++) to[i] = float(from[i]) / QA;
    for (int j = 0; j < N; j++) ((float*)p.feature_bias)[j] = float(net->feature_bias[j]) / QA;
    return true;
}

std::vector<Sample> read_file(const std::string& path, size_t most = ~size_t(0)) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        fprintf(stderr, "cannot read %s\n", path.c_str());
        exit(1);
    }
    std::vector<Sample> v(std::min(most, size_t(in.tellg()) / sizeof(Sample)));
    in.seekg(0);
    in.read((char*)v.data(), std::streamsize(v.size() * sizeof(Sample)));
    return v;
}

void shuffle(std::vector<Sample>& v, Rng& rng) {
    for (size_t i = v.size(); i > 1; i--) std::swap(v[i - 1], v[size_t((unsigned __int128)rng.next() * i >> 64)]);
}

}  // namespace

int main(int argc, char** argv) {
    std::map<std::string, std::string> args = {{"million", "100"}, {"batch", "16384"}, {"lr", "0.001"}, {"wdl", "0"}, {"threads", "4"}, {"seed", "1"}, {"decay", "0.01"},
                                               {"init", ""}, {"out", ""}, {"data", ""}, {"val", ""}, {"scale", "400"}, {"save", "50"}, {"final", "0.01"}};
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        size_t eq = a.find('=');
        if (eq == std::string::npos || !args.count(a.substr(0, eq))) return fprintf(stderr, "unknown argument %s\n", argv[i]), 1;
        args[a.substr(0, eq)] = a.substr(eq + 1);
    }
    if (args["out"].empty() || args["data"].empty()) return fputs("usage: train out=FILE data=A,B [val= million= batch= lr= final= wdl= scale= threads= decay= init= seed= save=]\n", stderr), 1;
    const int batch = std::stoi(args["batch"]), threads = std::clamp(std::stoi(args["threads"]), 1, 64);
    const float lr0 = std::stof(args["lr"]), last_lr = std::stof(args["final"]), wdl = std::stof(args["wdl"]), decay = std::stof(args["decay"]);
    target_scale = std::stof(args["scale"]);
    const u64 goal = u64(std::stod(args["million"]) * 1e6), save_every = u64(std::stod(args["save"]) * 1e6);
    Rng rng(std::stoull(args["seed"]));

    std::vector<std::string> files;
    for (size_t at = 0; at < args["data"].size();) {
        size_t comma = std::min(args["data"].find(',', at), args["data"].size());
        files.push_back(args["data"].substr(at, comma - at));
        at = comma + 1;
    }
    // Hold out whole blocks of consecutive positions, so that validation games are not also trained on.
    std::vector<Sample> held;
    auto is_held = [](size_t i) { return (i / 4096) % 40 == 7; };
    if (!args["val"].empty()) held = read_file(args["val"], 1000000);
    else for (size_t i = 0; auto& s : read_file(files[0])) if (is_held(i++) && held.size() < 1000000) held.push_back(s);
    const bool skip_held = args["val"].empty();

    auto fetch = [&](size_t turn, u64 seed) {
        std::vector<Sample> v = read_file(files[turn % files.size()]);
        if (skip_held && turn % files.size() == 0) {
            size_t n = 0;
            for (size_t i = 0; i < v.size(); i++) if (!is_held(i)) v[n++] = v[i];
            v.resize(n);
        }
        Rng r(seed);
        shuffle(v, r);
        return v;
    };

    auto p = std::make_unique<Params>(), m = std::make_unique<Params>(), v = std::make_unique<Params>();
    std::memset((void*)m.get(), 0, sizeof *m);
    std::memset((void*)v.get(), 0, sizeof *v);
    std::memset((void*)p.get(), 0, sizeof *p);
    auto uniform = [&](float r) { return (float(rng.next() >> 40) / float(1 << 24) * 2 - 1) * r; };
    // Every king region starts from the same weights.
    for (int i = 0; i < 768; i++)
        for (int j = 0; j < N; j++) {
            float x = uniform(0.06f);
            for (int r = 0; r < REGIONS; r++) ((float*)p->feature[r * 768 + i])[j] = x;
        }
    for (int j = 0; j < N; j++) ((float*)p->feature_bias)[j] = 0.2f + uniform(0.1f);
    for (int j = 0; j < BUCKETS * L1 * 2 * N; j++) ((float*)p->dense1)[j] = uniform(std::sqrt(256.0f / N) * 0.06f);
    for (int j = 0; j < BUCKETS * 2 * L1 * L2; j++) ((float*)p->dense2)[j] = uniform(0.3f);
    for (int j = 0; j < BUCKETS * L1; j++) ((float*)p->bias1)[j] = uniform(0.1f);
    for (int j = 0; j < BUCKETS * L2; j++) ((float*)p->bias2)[j] = 0.2f + uniform(0.2f);
    for (int j = 0; j < BUCKETS * L2; j++) ((float*)p->dense3)[j] = uniform(0.1f);
    if (!args["init"].empty() && !load_net(*p, args["init"])) return fprintf(stderr, "cannot load %s\n", args["init"].c_str()), 1;

    std::vector<std::unique_ptr<Params>> grads;
    for (int t = 0; t < threads; t++) grads.push_back(std::make_unique<Params>());
    for (auto& g : grads) std::memset((void*)g.get(), 0, sizeof *g);
    std::vector<double> loss(threads);
    auto parallel = [&](const std::function<void(int)>& f) {
        std::vector<std::thread> pool;
        for (int t = 1; t < threads; t++) pool.emplace_back(f, t);
        f(0);
        for (auto& t : pool) t.join();
    };
    // Measured against the search score alone, so that runs with different `wdl` can be compared.
    auto validate = [&] {
        parallel([&](int t) { loss[t] = process_many(*p, nullptr, held.data(), held.size(), t, threads, 0); });
        double sum = 0;
        for (double x : loss) sum += x;
        return sum / std::max<size_t>(held.size(), 1);
    };

    const u64 steps = goal / batch;
    u64 step = 0, reported = 0, saved = 0;
    double running = 0;
    printf("network 768x%d -> %d -> 16 -> 32 -> 1, %.0f million positions from %zu files, validation %.6f before training\n", REGIONS, N, goal / 1e6, files.size(), validate());
    fflush(stdout);
    auto t0 = std::chrono::steady_clock::now();
    auto next = std::async(std::launch::async, fetch, 0, rng.next());

    for (size_t turn = 0; step < steps; turn++) {
        std::vector<Sample> data = next.get();
        next = std::async(std::launch::async, fetch, turn + 1, rng.next());
        for (size_t at = 0; at + batch <= data.size() && step < steps; at += batch) {
            step++;
            const Sample* first = data.data() + at;
            // Warm up briefly, then follow a cosine down to a small fraction of the starting rate.
            const float progress = float(step) / float(steps), warm = std::min(1.0f, float(step) / 300);
            const float lr = lr0 * warm * (last_lr + (1 - last_lr) * 0.5f * (1 + std::cos(progress * 3.14159265f)));
            const float b1 = 0.9f, b2 = 0.999f;
            const float c1 = 1 / (1 - std::pow(b1, float(std::min<u64>(step, 100000)))), c2 = 1 / (1 - std::pow(b2, float(std::min<u64>(step, 100000))));
            parallel([&](int t) { loss[t] = process_many(*p, grads[t].get(), first, size_t(batch), t, threads, wdl); });
            // Adam with decoupled weight decay; gradients are cleared on the way.
            parallel([&](int t) {
                const size_t from = Params::BLOCKS * t / threads, to = Params::BLOCKS * (t + 1) / threads;
                V *w = p->flat(), *mm = m->flat(), *vv = v->flat();
                V* g[64];
                int copies = 0;
                for (auto& x : grads) g[copies++] = x->flat();
                const V zero = {};
                for (size_t i = from; i < to; i++) {
                    V x = zero;
                    for (int c = 0; c < copies; c++) x += g[c][i], g[c][i] = zero;
                    x /= float(batch);
                    mm[i] = b1 * mm[i] + (1 - b1) * x;
                    vv[i] = b2 * vv[i] + (1 - b2) * x * x;
                    V root = vv[i] * c2;
                    for (int k = 0; k < LANES; k++) root[k] = std::sqrt(root[k]);
                    w[i] -= lr * (mm[i] * c1 / (root + 1e-8f) + decay * w[i]);
                    if (i < Params::BOUNDED) {
                        const V top = zero + (i < Params::FEATURES ? FT_LIMIT : DENSE_LIMIT);
                        w[i] = w[i] > top ? top : w[i];
                        w[i] = w[i] < -top ? -top : w[i];
                    }
                }
            });
            for (double x : loss) running += x;

            const u64 done = step * batch;
            if (done - saved >= save_every || step == steps) {
                const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                printf("%.0fM: training %.6f validation %.6f, %.0fk positions/s, %.0f min left\n", done / 1e6, running / double((step - reported) * batch), validate(), done / s / 1000,
                       (goal - done) / (done / s) / 60);
                fflush(stdout);
                running = 0, reported = step, saved = done;
                if (!save_net(*p, args["out"])) return fprintf(stderr, "cannot write %s\n", args["out"].c_str()), 1;
            }
        }
    }
}
