// Trains the companions (src/policy.h: move and doubt predictors) of a finished evaluation network, which stays as it is.
//
// usage: train_policy net=nets/arbor.net out=nets/arbor.policy data=a.bin,b.bin [million=60] [batch=8192] [lr=0.002] [threads=4] [scale=330]
//
// Each sample must record the quiet move that was played. The network learns to give that move a high probability
// among all quiet moves of the position.
#include <algorithm>
#include <array>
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

#include "../src/datagen.h"
#include "../src/policy.h"

using nnue::HIDDEN;

namespace {

typedef float V __attribute__((vector_size(64), may_alias));
constexpr int LANES = 16, IN = 2 * HIDDEN / LANES, W = policy::WIDTH, WV = W / LANES;

struct Params {
    V dense[W][IN];
    V bias[WV];
    V to[6][64][WV], from[6][64][WV];
    V to_bias[6][64 / LANES], from_bias[6][64 / LANES];
    V effect[6][policy::EFFECTS / LANES];
    static constexpr size_t BOUNDED = W * IN;
    static constexpr size_t BLOCKS = BOUNDED + WV + 2 * 6 * 64 * WV + 2 * 6 * 64 / LANES + 6 * policy::EFFECTS / LANES;
    V* flat() { return &dense[0][0]; }
};
static_assert(sizeof(Params) == Params::BLOCKS * sizeof(V));

float total(const V& v) {
    float t = 0;
    for (int i = 0; i < LANES; i++) t += v[i];
    return t;
}

bool rebuild(const Sample& s, Position& out) {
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
    // Samples do not record castling rights; assume them wherever king and rook are still at home.
    auto p = Position::from_fen(fen + (s.stm ? " b KQkq - 0 1" : " w KQkq - 0 1"));
    if (!p) return false;
    out = *p;
    return true;
}

struct Tally {
    double loss = 0;
    u64 used = 0, first = 0, top3 = 0, moves = 0;
    void operator+=(const Tally& o) { loss += o.loss, used += o.used, first += o.first, top3 += o.top3, moves += o.moves; }
};

struct Scratch {
    nnue::Accumulator acc;
    nnue::Cache cache;
    Scratch() { cache.clear(); }
};

void learn(const Params& p, Params* g, const Sample& s, Scratch& scratch, Tally& tally) {
    Position pos;
    if (!s.move || !rebuild(s, pos)) return;
    MoveList list;
    generate<QUIET>(pos, list);
    int played = -1;
    for (int i = 0; i < list.size; i++) if (list.moves[i].v == s.move) played = i;
    if (played < 0 || list.size < 2) return;

    alignas(64) u8 raw[2 * HIDDEN];
    scratch.acc.ready[0] = scratch.acc.ready[1] = false;
    scratch.acc.dirty = Dirty{};
    nnue::activations(pos, &scratch.acc, 0, scratch.cache, raw);
    V in[IN];
    for (int i = 0; i < 2 * HIDDEN; i++) ((float*)in)[i] = float(raw[i]) * (1.0f / nnue::QACT);

    float h[W];
    constexpr int PACK = 8;
    for (int k = 0; k < W; k += PACK) {
        V sum[PACK] = {};
        for (int j = 0; j < IN; j++) for (int q = 0; q < PACK; q++) sum[q] += in[j] * p.dense[k + q][j];
        for (int q = 0; q < PACK; q++) h[k + q] = total(sum[q]) + ((const float*)p.bias)[k + q];
    }
    V hv[WV];
    std::memcpy(hv, h, sizeof h);

    const nnue::View view(pos.stm(), pos.king(pos.stm()));
    float out[256], top = -1e9f;
    int kind[256], to[256], from[256], effect[256];
    const policy::Effects effects(pos);
    for (int i = 0; i < list.size; i++) {
        const Move m = list.moves[i];
        kind[i] = type_of(pos.moved(m)), to[i] = m.to() ^ view.flip, from[i] = m.from() ^ view.flip, effect[i] = effects.index(m);
        V sum = {};
        for (int k = 0; k < WV; k++) sum += hv[k] * (p.to[kind[i]][to[i]][k] + p.from[kind[i]][from[i]][k]);
        out[i] = total(sum) + ((const float*)p.to_bias[kind[i]])[to[i]] + ((const float*)p.from_bias[kind[i]])[from[i]] + ((const float*)p.effect[kind[i]])[effect[i]];
        top = std::max(top, out[i]);
    }
    float all = 0;
    for (int i = 0; i < list.size; i++) all += std::exp(out[i] - top);
    int better = 0;
    for (int i = 0; i < list.size; i++) better += i != played && out[i] >= out[played];
    tally.loss += std::log(all) + top - out[played];
    tally.used++, tally.first += better == 0, tally.top3 += better < 3, tally.moves += list.size;
    if (!g) return;

    V dh[WV] = {};
    for (int i = 0; i < list.size; i++) {
        const float d = std::exp(out[i] - top) / all - (i == played);
        for (int k = 0; k < WV; k++) {
            dh[k] += d * (p.to[kind[i]][to[i]][k] + p.from[kind[i]][from[i]][k]);
            g->to[kind[i]][to[i]][k] += d * hv[k];
            g->from[kind[i]][from[i]][k] += d * hv[k];
        }
        ((float*)g->to_bias[kind[i]])[to[i]] += d;
        ((float*)g->from_bias[kind[i]])[from[i]] += d;
        ((float*)g->effect[kind[i]])[effect[i]] += d;
    }
    for (int k = 0; k < WV; k++) g->bias[k] += dh[k];
    for (int k = 0; k < W; k += PACK)
        for (int j = 0; j < IN; j++) for (int q = 0; q < PACK; q++) g->dense[k + q][j] += ((float*)dh)[k + q] * in[j];
}

// Fits the doubt predictor: for each output bucket, the logarithm of the expected error as a weighted sum of the
// evaluation network's last layers. Minimises log(s) + error / s, which is least when s is the mean error.
struct Doubt { float w[nnue::BUCKETS][nnue::SUMMARY + 1]; };

Doubt fit_doubt(const std::vector<Sample>& data, float scale, int threads) {
    constexpr int F = nnue::SUMMARY + 1;
    const size_t n = std::min<size_t>(data.size(), 3000000), held = n / 6;
    std::vector<std::array<float, F>> x(n);
    std::vector<float> e(n);
    std::vector<u8> bucket(n);
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; t++)
        pool.emplace_back([&, t] {
            Scratch s;
            for (size_t i = t; i < n; i += threads) {
                Position p;
                e[i] = -1;
                const float want = data[i].score * float(nnue::SCALE) / scale;
                if (std::fabs(want) > 1000 || !rebuild(data[i], p)) continue;
                s.acc.ready[0] = s.acc.ready[1] = false;
                s.acc.dirty = Dirty{};
                const int got = nnue::evaluate(p, &s.acc, 0, s.cache, x[i].data());
                x[i][F - 1] = 1;
                bucket[i] = u8(nnue::output_bucket(popcount(p.occ())));
                e[i] = std::min(std::fabs(float(got) - want), 800.0f) / 100;
            }
        });
    for (auto& t : pool) t.join();

    Doubt d{}, m{}, v{};
    for (auto& row : d.w) row[F - 1] = -0.5f;
    auto expected = [&](size_t i) {
        float z = 0;
        for (int k = 0; k < F; k++) z += d.w[bucket[i]][k] * x[i][k];
        return std::exp(std::clamp(z, -4.0f, 2.0f));
    };
    constexpr int EPOCHS = 8, BATCH = 4096;
    const float steps = float(EPOCHS) * float(n - held) / BATCH;
    int step = 0;
    for (int epoch = 0; epoch < EPOCHS; epoch++)
        for (size_t at = held; at + BATCH <= n; at += BATCH) {
            Doubt g{};
            for (size_t i = at; i < at + BATCH; i++) {
                if (e[i] < 0) continue;
                const float slope = (1 - e[i] / expected(i)) / BATCH;
                for (int k = 0; k < F; k++) g.w[bucket[i]][k] += slope * x[i][k];
            }
            step++;
            const float lr = 0.01f * std::max(0.05f, 1 - step / steps);
            const float c1 = 1 / (1 - std::pow(0.9f, float(step))), c2 = 1 / (1 - std::pow(0.999f, float(step)));
            for (int b = 0; b < nnue::BUCKETS; b++)
                for (int k = 0; k < F; k++) {
                    const float q = g.w[b][k];
                    m.w[b][k] = 0.9f * m.w[b][k] + 0.1f * q;
                    v.w[b][k] = 0.999f * v.w[b][k] + 0.001f * q * q;
                    d.w[b][k] -= lr * m.w[b][k] * c1 / (std::sqrt(v.w[b][k] * c2) + 1e-7f);
                }
        }
    std::vector<std::pair<float, float>> r;
    for (size_t i = 0; i < held; i++) if (e[i] >= 0) r.push_back({expected(i) * 100, e[i] * 100});
    std::sort(r.begin(), r.end());
    printf("doubt on held-out positions, in fifths (predicted / actual mean error in centipawns):");
    for (int k = 0; k < 5; k++) {
        const size_t q = r.size() / 5;
        double a = 0, c = 0;
        for (size_t i = k * q; i < (k + 1) * q; i++) a += r[i].first, c += r[i].second;
        printf("  %.0f / %.0f", a / q, c / q);
    }
    puts("");
    return d;
}

bool write(const Params& p, const Doubt& doubt, const std::string& path) {
    auto net = std::make_unique<policy::Network>();
    for (int k = 0; k < W; k++)
        for (int i = 0; i < 2 * HIDDEN; i++)
            net->dense[k / nnue::L1][i / 4][k % nnue::L1 * 4 + i % 4] = i8(std::lround(std::clamp(((const float*)p.dense[k])[i] * nnue::QB, -127.0f, 127.0f)));
    std::memcpy(net->bias, p.bias, sizeof net->bias);
    std::memcpy(net->to, p.to, sizeof net->to);
    std::memcpy(net->from, p.from, sizeof net->from);
    std::memcpy(net->to_bias, p.to_bias, sizeof net->to_bias);
    std::memcpy(net->from_bias, p.from_bias, sizeof net->from_bias);
    std::memcpy(net->effect, p.effect, sizeof net->effect);
    for (int b = 0; b < nnue::BUCKETS; b++) {
        std::memcpy(net->doubt[b], doubt.w[b], sizeof net->doubt[b]);
        net->doubt_bias[b] = doubt.w[b][nnue::SUMMARY];
    }
    return policy::save(*net, path);
}

std::vector<Sample> read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) { fprintf(stderr, "cannot read %s\n", path.c_str()); exit(1); }
    std::vector<Sample> v(size_t(in.tellg()) / sizeof(Sample));
    in.seekg(0);
    in.read((char*)v.data(), std::streamsize(v.size() * sizeof(Sample)));
    return v;
}

}  // namespace

int main(int argc, char** argv) {
    std::map<std::string, std::string> args = {{"net", ""}, {"out", ""}, {"data", ""}, {"million", "60"}, {"batch", "8192"}, {"lr", "0.002"}, {"threads", "4"}, {"seed", "1"}, {"scale", "330"}};
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        size_t eq = a.find('=');
        if (eq == std::string::npos || !args.count(a.substr(0, eq))) return fprintf(stderr, "unknown argument %s\n", argv[i]), 1;
        args[a.substr(0, eq)] = a.substr(eq + 1);
    }
    if (args["net"].empty() || args["out"].empty() || args["data"].empty()) return fputs("usage: train_policy net=FILE out=FILE data=A,B [million= batch= lr= threads= seed=]\n", stderr), 1;
    init_bitboards();
    if (!nnue::load(args["net"])) return fprintf(stderr, "cannot load %s\n", args["net"].c_str()), 1;
    const int batch = std::stoi(args["batch"]), threads = std::clamp(std::stoi(args["threads"]), 1, 64);
    const float lr0 = std::stof(args["lr"]);
    const u64 steps = u64(std::stod(args["million"]) * 1e6) / batch;
    Rng rng(std::stoull(args["seed"]));

    std::vector<std::string> files;
    for (size_t at = 0; at < args["data"].size();) {
        size_t comma = std::min(args["data"].find(',', at), args["data"].size());
        files.push_back(args["data"].substr(at, comma - at));
        at = comma + 1;
    }
    std::vector<Sample> data = read_file(files[0]);
    const size_t keep = std::min<size_t>(200000, data.size() / 10);
    const std::vector<Sample> held(data.end() - keep, data.end());
    data.resize(data.size() - keep);
    const Doubt doubt = fit_doubt(data, std::stof(args["scale"]), threads);
    fflush(stdout);

    auto p = std::make_unique<Params>(), m = std::make_unique<Params>(), v = std::make_unique<Params>();
    for (auto* x : {p.get(), m.get(), v.get()}) std::memset((void*)x, 0, sizeof *x);
    auto uniform = [&](float r) { return (float(rng.next() >> 40) / float(1 << 24) * 2 - 1) * r; };
    for (int i = 0; i < W * 2 * HIDDEN; i++) ((float*)p->dense)[i] = uniform(0.04f);
    for (int i = 0; i < 6 * 64 * W; i++) ((float*)p->to)[i] = uniform(0.2f), ((float*)p->from)[i] = uniform(0.2f);

    std::vector<std::unique_ptr<Params>> grads;
    std::vector<std::unique_ptr<Scratch>> scratch;
    for (int t = 0; t < threads; t++) {
        grads.push_back(std::make_unique<Params>());
        scratch.push_back(std::make_unique<Scratch>());
        std::memset((void*)grads[t].get(), 0, sizeof(Params));
    }
    auto parallel = [&](const std::function<void(int)>& f) {
        std::vector<std::thread> pool;
        for (int t = 1; t < threads; t++) pool.emplace_back(f, t);
        f(0);
        for (auto& t : pool) t.join();
    };
    auto report = [&](const char* name, const Tally& t) {
        printf("%s: loss %.4f, right first time %.1f%%, in the top three %.1f%% (%.0f moves to choose from)", name, t.loss / t.used, 100.0 * t.first / t.used, 100.0 * t.top3 / t.used, double(t.moves) / t.used);
    };
    auto validate = [&] {
        std::vector<Tally> part(threads);
        parallel([&](int t) { for (size_t i = t; i < held.size(); i += threads) learn(*p, nullptr, held[i], *scratch[t], part[t]); });
        Tally all;
        for (auto& x : part) all += x;
        return all;
    };
    const auto t0 = std::chrono::steady_clock::now();
    size_t file = 0, at = data.size();
    for (u64 step = 1; step <= steps; step++) {
        if (at + batch > data.size()) {
            if (step > 1) data = read_file(files[++file % files.size()]);
            if (file % files.size() == 0 && data.size() > keep && step > 1) data.resize(data.size() - keep);
            for (size_t i = data.size(); i > 1; i--) std::swap(data[i - 1], data[size_t((unsigned __int128)rng.next() * i >> 64)]);
            at = 0;
        }
        const Sample* first = data.data() + at;
        at += batch;
        std::vector<Tally> part(threads);
        parallel([&](int t) { for (int i = t; i < batch; i += threads) learn(*p, grads[t].get(), first[i], *scratch[t], part[t]); });
        Tally all;
        for (auto& x : part) all += x;
        const float progress = float(step) / steps, lr = lr0 * std::min(1.0f, step / 200.0f) * (0.02f + 0.98f * 0.5f * (1 + std::cos(progress * 3.14159265f)));
        const float c1 = 1 / (1 - std::pow(0.9f, float(std::min<u64>(step, 100000)))), c2 = 1 / (1 - std::pow(0.999f, float(std::min<u64>(step, 100000))));
        V *w = p->flat(), *mm = m->flat(), *vv = v->flat();
        const V zero = {}, limit = zero + 127.0f / nnue::QB;
        for (size_t i = 0; i < Params::BLOCKS; i++) {
            V x = zero;
            for (auto& g : grads) x += g->flat()[i], g->flat()[i] = zero;
            x /= float(std::max<u64>(all.used, 1));
            mm[i] = 0.9f * mm[i] + 0.1f * x;
            vv[i] = 0.999f * vv[i] + 0.001f * x * x;
            V root = vv[i] * c2;
            for (int k = 0; k < LANES; k++) root[k] = std::sqrt(root[k]);
            w[i] -= lr * mm[i] * c1 / (root + 1e-8f);
            if (i < Params::BOUNDED) w[i] = w[i] > limit ? limit : w[i] < -limit ? -limit : w[i];
        }
        if (step % std::max<u64>(1, steps / 10) == 0 || step == steps) {
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            printf("%.0fM ", step * batch / 1e6);
            report("held out", validate());
            printf(", %.0fk/s\n", step * batch / s / 1000);
            fflush(stdout);
            if (!write(*p, doubt, args["out"])) return fprintf(stderr, "cannot write %s\n", args["out"].c_str()), 1;
        }
    }
}
