#include "field.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <thread>

namespace field {
namespace {

constexpr int MAX_T = 24;
thread_local float WORTH[6] = {1, 3, 3.2f, 5, 9.5f, 10};
constexpr float NEGLIGIBLE = 1e-3f;

struct Ray { int length; i8 square[7]; };
struct Geometry {
    Ray ray[64][8];      // N, S, E, W, NE, NW, SE, SW
    i8 hop[2][64][8];    // knight and king targets, -1 at the end
    int hops[2][64];
    Geometry() {
        constexpr int D[8][2] = {{0, 1}, {0, -1}, {1, 0}, {-1, 0}, {1, 1}, {-1, 1}, {1, -1}, {-1, -1}};
        constexpr int N[8][2] = {{1, 2}, {2, 1}, {-1, 2}, {-2, 1}, {1, -2}, {2, -1}, {-1, -2}, {-2, -1}};
        for (int s = 0; s < 64; s++) {
            for (int d = 0; d < 8; d++) {
                ray[s][d].length = 0;
                for (int f = s % 8 + D[d][0], r = s / 8 + D[d][1]; f >= 0 && f < 8 && r >= 0 && r < 8; f += D[d][0], r += D[d][1]) ray[s][d].square[ray[s][d].length++] = i8(r * 8 + f);
            }
            for (int k = 0; k < 2; k++) {
                hops[k][s] = 0;
                for (int d = 0; d < 8; d++) {
                    const int f = s % 8 + (k ? D : N)[d][0], r = s / 8 + (k ? D : N)[d][1];
                    if (f >= 0 && f < 8 && r >= 0 && r < 8) hop[k][s][hops[k][s]++] = i8(r * 8 + f);
                }
            }
        }
    }
};
const Geometry G;

struct Body {
    PieceType type;
    Color color;
    int start;
};

struct State {
    int n = 0, horizon;
    Body body[32];
    float cloud[32][MAX_T + 1][64];  // chance of being there, alive, just before ply t
    float worth[32][MAX_T + 1][64];  // to its own side, if there just before ply t
    float full[MAX_T + 1][2][64];    // chance that a square is occupied by each colour
    float reach[32][MAX_T + 1][64];  // chance that the piece could capture on a square at ply t
    float home[32][MAX_T + 1];       // average worth of the piece if it stays where it is
    float price[MAX_T + 1];
};

float gate(float gain, float heat) { return 1 / (1 + std::exp(-std::clamp(gain / heat, -30.0f, 30.0f))); }

// Calls visit(target, chance that the way there is open) for every square a piece could go to.
// The piece's own cloud does not stand in its own way.
template <class F>
void each_target(const State& s, int i, int from, int t, F&& visit) {
    const PieceType type = s.body[i].type;
    const float (*full)[64] = s.full[t];
    if (type == KNIGHT || type == KING) {
        const int k = type == KING;
        for (int h = 0; h < G.hops[k][from]; h++) visit(int(G.hop[k][from][h]), 1.0f);
        return;
    }
    const int first = type == BISHOP ? 4 : 0, last = type == ROOK ? 4 : 8;
    for (int d = first; d < last; d++) {
        const Ray& r = G.ray[from][d];
        float open = 1;
        for (int k = 0; k < r.length; k++) {
            const int to = r.square[k];
            visit(to, open);
            open *= std::max(0.0f, 1 - std::max(0.0f, full[0][to] + full[1][to] - s.cloud[i][t][to]));
            if (open < NEGLIGIBLE) break;
        }
    }
}

template <class F>
void each_pawn_capture(Color c, int from, F&& visit) {
    const int up = c == WHITE ? 8 : -8, f = from & 7;
    if (from + up < 0 || from + up > 63) return;
    if (f > 0) visit(from + up - 1);
    if (f < 7) visit(from + up + 1);
}

void occupancy(State& s) {
    std::memset(s.full, 0, sizeof s.full);
    for (int t = 0; t <= s.horizon; t++)
        for (int i = 0; i < s.n; i++)
            for (int q = 0; q < 64; q++) s.full[t][s.body[i].color][q] += s.cloud[i][t][q];
    for (int t = 0; t <= s.horizon; t++)
        for (auto& side : s.full[t]) for (float& x : side) x = std::min(x, 1.0f);
}

void reaches(State& s) {
    for (int i = 0; i < s.n; i++)
        for (int t = 0; t < s.horizon; t++) {
            float* out = s.reach[i][t];
            std::fill(out, out + 64, 0.0f);
            for (int q = 0; q < 64; q++) {
                const float here = s.cloud[i][t][q];
                if (here < NEGLIGIBLE) continue;
                if (s.body[i].type == PAWN) each_pawn_capture(s.body[i].color, q, [&](int to) { out[to] += here; });
                else each_target(s, i, q, t, [&](int to, float open) { out[to] += here * open; });
            }
        }
}

// One pass backwards in time: what is every piece worth on every square, given everyone's clouds?
void worths(State& s, const Settings& set, Color first) {
    for (int i = 0; i < s.n; i++) {
        const Body& b = s.body[i];
        for (int q = 0; q < 64; q++) {
            float w = WORTH[b.type];
            // At the horizon nothing is known but the rules: a pawn is worth more the nearer it is to promoting.
            if (b.type == PAWN) {
                const int left = b.color == WHITE ? 7 - q / 8 : q / 8;
                w = left == 0 ? WORTH[QUEEN] - 0.5f : 1 + 0.12f * float(6 - left) + (left <= 2 ? 0.6f : 0.0f);
            }
            s.worth[i][s.horizon][q] = w;
        }
    }
    for (int t = s.horizon - 1; t >= 0; t--) {
        const Color mover = Color(first ^ (t & 1));
        for (int i = 0; i < s.n; i++) {
            s.home[i][t + 1] = 0;
            float mass = 0;
            for (int q = 0; q < 64; q++) s.home[i][t + 1] += s.cloud[i][t][q] * s.worth[i][t + 1][q], mass += s.cloud[i][t][q];
            s.home[i][t + 1] = mass > NEGLIGIBLE ? s.home[i][t + 1] / mass : WORTH[s.body[i].type];
        }
        // What stands on each square for the taking, if anything.
        float prize[2][64] = {}, there[2][64] = {};
        for (int j = 0; j < s.n; j++)
            for (int q = 0; q < 64; q++) {
                const float c = s.cloud[j][t][q];
                if (c < NEGLIGIBLE) continue;
                prize[s.body[j].color][q] += c * s.worth[j][t + 1][q], there[s.body[j].color][q] += c;
            }
        for (int i = 0; i < s.n; i++) {
            const Body& b = s.body[i];
            float *now = s.worth[i][t], *next = s.worth[i][t + 1];
            if (b.color == mover) {
                // It may move, if that gains more than a tempo costs.
                for (int q = 0; q < 64; q++) {
                    const float stay = next[q];
                    float best = 0;
                    auto option = [&](int to, float open, float gain) {
                        const float chance = open * std::max(0.0f, 1 - (s.full[t][b.color][to] - s.cloud[i][t][to]));
                        const float net = gain + next[to] - stay - s.price[t];
                        if (net > 0) best = std::max(best, chance * net);
                    };
                    if (b.type == PAWN) {
                        const int up = b.color == WHITE ? 8 : -8, rank = b.color == WHITE ? q / 8 : 7 - q / 8;
                        if (rank == 0 || rank == 7) { now[q] = stay; continue; }
                        const float clear = std::max(0.0f, 1 - s.full[t][0][q + up] - s.full[t][1][q + up]);
                        option(q + up, clear, 0);
                        if (rank == 1) option(q + 2 * up, clear * std::max(0.0f, 1 - s.full[t][0][q + 2 * up] - s.full[t][1][q + 2 * up]), 0);
                        each_pawn_capture(b.color, q, [&](int to) {
                            const float c = there[~b.color][to];
                            if (c > NEGLIGIBLE) option(to, std::min(c, 1.0f), prize[~b.color][to] / c);
                        });
                    } else {
                        each_target(s, i, q, t, [&](int to, float open) { option(to, open, prize[~b.color][to]); });
                    }
                    now[q] = stay + best;
                }
            } else {
                // It may be taken: by every enemy that can get there and would gain by it.
                for (int q = 0; q < 64; q++) {
                    float survive = 1;
                    for (int k = 0; k < s.n; k++) {
                        if (s.body[k].color != mover) continue;
                        const float can = s.reach[k][t][q];
                        if (can < NEGLIGIBLE) continue;
                        const float gain = next[q] + s.worth[k][t + 1][q] - s.home[k][t + 1] - s.price[t];
                        survive *= 1 - std::min(can, 1.0f) * gate(gain - set.heat, set.heat);
                    }
                    now[q] = next[q] * survive;
                }
            }
        }
    }
}

// One pass forwards in time: where do the clouds drift, if every piece does what pays best? Also re-prices tempi.
void drift(State& s, const Settings& set, Color first) {
    static thread_local float fresh[32][64], taken[2][64];
    for (int t = 0; t < s.horizon; t++) {
        const Color mover = Color(first ^ (t & 1));
        float prize[64] = {}, there[64] = {};
        for (int j = 0; j < s.n; j++)
            if (s.body[j].color != mover)
                for (int q = 0; q < 64; q++) if (s.cloud[j][t][q] > NEGLIGIBLE) prize[q] += s.cloud[j][t][q] * s.worth[j][t + 1][q], there[q] += s.cloud[j][t][q];
        std::memset(taken, 0, sizeof taken);
        float moving = 0;
        for (int i = 0; i < s.n; i++) {
            const Body& b = s.body[i];
            std::fill(fresh[i], fresh[i] + 64, 0.0f);
            if (b.color != mover) continue;
            for (int q = 0; q < 64; q++) {
                const float here = s.cloud[i][t][q];
                if (here < NEGLIGIBLE) continue;
                const float stay = s.worth[i][t + 1][q];
                int target[32], n = 0;
                float weight[32], sum = 0;
                auto option = [&](int to, float open, float gain) {
                    const float chance = open * std::max(0.0f, 1 - (s.full[t][b.color][to] - s.cloud[i][t][to]));
                    const float net = gain + s.worth[i][t + 1][to] - stay - s.price[t];
                    const float w = chance * std::exp(std::clamp(net / set.heat, -30.0f, 20.0f));
                    if (w < 1e-6f || n == 32) return;
                    target[n] = to, weight[n++] = w, sum += w;
                };
                if (b.type == PAWN) {
                    const int up = b.color == WHITE ? 8 : -8, rank = b.color == WHITE ? q / 8 : 7 - q / 8;
                    if (rank > 0 && rank < 7) {
                        const float clear = std::max(0.0f, 1 - s.full[t][0][q + up] - s.full[t][1][q + up]);
                        option(q + up, clear, 0);
                        if (rank == 1) option(q + 2 * up, clear * std::max(0.0f, 1 - s.full[t][0][q + 2 * up] - s.full[t][1][q + 2 * up]), 0);
                        each_pawn_capture(b.color, q, [&](int to) { if (there[to] > NEGLIGIBLE) option(to, std::min(there[to], 1.0f), prize[to] / there[to]); });
                    }
                } else {
                    each_target(s, i, q, t, [&](int to, float open) { option(to, open, prize[to]); });
                }
                const float leave = here * sum / (1 + sum);
                fresh[i][q] += here - leave;
                moving += leave;
                for (int k = 0; k < n; k++) {
                    const float flow = leave * weight[k] / sum;
                    fresh[i][target[k]] += flow;
                    taken[~mover][target[k]] += flow;
                }
            }
        }
        // The price of a tempo rises while more than one piece wants to move, and falls while none does.
        s.price[t] = std::max(0.0f, s.price[t] + 0.5f * (moving - 1) * std::max(0.3f, std::min(s.price[t], 6.0f)));
        for (int i = 0; i < s.n; i++)
            for (int q = 0; q < 64; q++) {
                float x = fresh[i][q];
                if (s.body[i].color != mover) x = s.cloud[i][t][q] * std::max(0.0f, 1 - taken[s.body[i].color][q]);
                s.cloud[i][t + 1][q] = set.damping * s.cloud[i][t + 1][q] + (1 - set.damping) * x;
            }
    }
}

}  // namespace

Settled settle(const Position& pos, const Settings& set) {
    static thread_local State s;
    s.n = 0;
    s.horizon = std::min(set.horizon, MAX_T);
    WORTH[KING] = set.king;
    for (u64 b = pos.occ(); b;) {
        const Square q = pop_lsb(b);
        s.body[s.n++] = {type_of(pos.board[q]), color_of(pos.board[q]), q};
    }
    // Begin with everything standing still.
    std::memset(s.cloud, 0, sizeof s.cloud);
    for (int i = 0; i < s.n; i++) for (int t = 0; t <= s.horizon; t++) s.cloud[i][t][s.body[i].start] = 1;
    for (float& p : s.price) p = 0.3f;

    Settled r;
    float average = 0;
    int counted = 0;
    for (int round = 0; round < set.rounds; round++) {
        occupancy(s);
        reaches(s);
        worths(s, set, pos.stm());
        float balance = 0;
        for (int i = 0; i < s.n; i++) balance += (s.body[i].color == pos.stm() ? 1 : -1) * s.worth[i][0][s.body[i].start];
        r.change = std::fabs(balance - r.balance);
        r.balance = balance;
        if (set.share > 0) {
            // What is left at the horizon. Unlike the hopes, this counts every capture once.
            float left = 0;
            for (int i = 0; i < s.n; i++) {
                float sum = 0;
                for (int q = 0; q < 64; q++) sum += s.cloud[i][s.horizon][q] * s.worth[i][s.horizon][q];
                left += s.body[i].color == pos.stm() ? sum : -sum;
            }
            balance += set.share * (left - balance);
        }
        // The field may circle around its balance instead of resting there, so average the later rounds.
        if (round >= set.rounds / 2) average += balance, counted++;
        drift(s, set, pos.stm());
    }
    r.balance = average / float(std::max(counted, 1));
    r.tempo = s.price[0];
    return r;
}

std::vector<Choice> consider(const Position& pos, const std::vector<u64>& history, const Settings& set, int threads) {
    MoveList list;
    generate<ALL>(pos, list);
    std::vector<Choice> out(list.size);
    std::atomic<int> next{0};
    auto work = [&] {
        for (int i; (i = next++) < list.size;) {
            Position after = pos;
            after.make(list.moves[i]);
            MoveList replies;
            generate<ALL>(after, replies);
            float v;
            if (!replies.size) v = after.in_check() ? 1000 : 0;
            else if (after.insufficient_material() || after.rule50 >= 100 || std::count(history.begin(), history.end(), after.key) >= 2) v = 0;
            else v = -settle(after, set).balance;
            out[i] = {list.moves[i], v};
        }
    };
    std::vector<std::thread> pool;
    for (int t = 1; t < threads; t++) pool.emplace_back(work);
    work();
    for (auto& t : pool) t.join();
    std::stable_sort(out.begin(), out.end(), [](const Choice& a, const Choice& b) { return a.balance > b.balance; });
    return out;
}

}  // namespace field
