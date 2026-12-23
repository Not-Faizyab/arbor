#include "belief.h"

#include <algorithm>
#include <cmath>

namespace {

float to_value(int cp) {
    if (is_mate_score(cp)) return cp > 0 ? 1 - 0.0002f * float(MATE - cp) : -1 + 0.0002f * float(MATE + cp);
    return 0.95f * float(2 / (1 + std::exp(-cp / 400.0)) - 1);
}
int to_cp(float v) {
    const double x = std::clamp(double(v) / 0.95, -0.9995, 0.9995);
    return int(400 * std::log((1 + x) / (1 - x)));
}
double normal_cdf(double x) { return 0.5 * std::erfc(-x * 0.70710678118654752); }

// How many standard deviations above the mean leave probability p beyond them (Abramowitz and Stegun 26.2.23).
float deviations(float p) {
    const float t = std::sqrt(-2 * std::log(std::clamp(p, 1e-5f, 0.5f)));
    return t - (2.515517f + t * (0.802853f + t * 0.010328f)) / (1 + t * (1.432788f + t * (0.189269f + t * 0.001308f)));
}

struct Belief { double mean, var; };

// The larger of two independent normal values, again as a normal (Clark 1961).
Belief larger(Belief a, Belief b) {
    const double s = std::sqrt(a.var + b.var);
    if (s < 1e-9) return a.mean >= b.mean ? a : b;
    const double z = (a.mean - b.mean) / s, below = normal_cdf(z), density = std::exp(-0.5 * z * z) * 0.3989422804;
    const double mean = a.mean * below + b.mean * (1 - below) + s * density;
    const double square = (a.mean * a.mean + a.var) * below + (b.mean * b.mean + b.var) * (1 - below) + (a.mean + b.mean) * s * density;
    return {mean, std::max(0.0, square - mean * mean)};
}

}  // namespace

float BeliefSearch::gauss() {
    const double u = (double(rng.next() >> 11) + 1) / 9007199254740993.0, v = double(rng.next() >> 11) / 9007199254740992.0;
    return float(std::sqrt(-2 * std::log(u)) * std::cos(6.283185307179586 * v));
}

void BeliefSearch::look(u32 id, u64 budget) {
    Limits limits;
    limits.nodes = budget;
    shared.begin(limits, tree[id].pos.stm(), 0, false);
    const SearchResult r = worker.think(tree[id].pos, path);
    used += worker.nodes();
    Node& n = tree[id];
    n.state = SEEN;
    n.looked = u32(budget);
    if (!r.best) {  // no legal moves
        n.value = n.pos.in_check() ? -1 : 0, n.spread = 0, n.state = SETTLED;
        return;
    }
    n.reply = r.best;
    n.value = to_value(r.score);
    if (is_mate_score(r.score)) {
        n.spread = 0, n.state = SETTLED;
        return;
    }
    // Fitted to how far short searches were from searches of 150,000 positions.
    const float d = std::min(float(r.doubt) / 50, 4.0f);
    n.spread = (0.028f + 0.026f * d) * std::pow(1000.0f / float(std::max<u64>(budget, 100)), 0.17f) * float(settings.width) / 1000;
    n.spread *= 1 - n.value * n.value * 0.8f;  // nearly decided positions rarely change
}

void BeliefSearch::open(u32 id) {
    MoveList all, quiet;
    const Position pos = tree[id].pos;
    generate<ALL>(pos, all);
    generate<QUIET>(pos, quiet);
    float opinion[256];
    worker.opinions(pos, quiet, opinion);
    const u32 first = u32(tree.size());
    const float value = tree[id].value, spread = tree[id].spread;
    const Move reply = tree[id].reply;
    for (Move m : all) {
        Node c;
        c.pos = pos;
        c.pos.make(m);
        c.move = m;
        if (m == reply) {
            c.value = -value, c.spread = spread;
        } else {
            // Fitted: how far behind the best move others turn out to be, by the move predictor's opinion.
            float o = pos.see_ge(m, 0) ? 0.5f : -3.5f;
            for (int i = 0; i < quiet.size; i++) if (quiet.moves[i] == m) o = std::clamp(opinion[i], -5.0f, 2.0f);
            const float gap = o > 0 ? 0.40f - 0.02f * o : 0.42f - 0.10f * o;
            // Wide enough that the move beats the best one as often as the predictor says it is the best one.
            const float chance = 0.35f * std::exp(o) / float(all.size);
            const float room = value > 0 ? 1 + value : 1 + value * 0.5f;  // a side that is lost has less to lose
            c.value = -(value - gap * 0.5f * std::min(room, 1.0f));
            c.spread = gap * 0.5f / deviations(chance) * float(settings.width) / 1000;
        }
        // Repetition, the 50-move rule and bare material settle a position at once.
        int before = 0;
        for (size_t i = 0; i < path.size(); i++) if (path[i] == c.pos.key) before += i >= game_keys ? 2 : 1;
        if (before >= 2 || c.pos.rule50 >= 100 || c.pos.insufficient_material()) c.value = 0, c.spread = 0, c.state = SETTLED;
        tree.push_back(c);
    }
    tree[id].first = first;
    tree[id].count = u16(all.size);
    tree[id].state = OPEN;
}

void BeliefSearch::settle(u32 id) {
    Node& n = tree[id];
    u32 order[6] = {};
    int kept = 0;
    // The six best moves decide the belief; the rest hardly add to it.
    for (u32 c = n.first; c < n.first + n.count; c++) {
        int at = kept;
        while (at > 0 && tree[order[at - 1]].value > tree[c].value) at--;
        if (at >= 6) continue;
        for (int i = std::min(kept, 5); i > at; i--) order[i] = order[i - 1];
        order[at] = c;
        kept = std::min(kept + 1, 6);
    }
    Belief b{-tree[order[0]].value, double(tree[order[0]].spread) * tree[order[0]].spread};
    const double best = b.mean;
    for (int i = 1; i < kept; i++) b = larger(b, {-tree[order[i]].value, double(tree[order[i]].spread) * tree[order[i]].spread});
    n.value = float(std::clamp(best + (b.mean - best) * settings.optimism / 1000.0, -1.0, 1.0));
    n.spread = float(std::sqrt(b.var));
    n.reply = tree[order[0]].move;
}

// Draws a plausible value for each move and returns the best. At the root, half the time, returns instead the best of
// the others: telling the two leading moves apart is what the decision needs (top-two Thompson sampling, Russo 2016).
u32 BeliefSearch::pick(u32 id, bool at_root) {
    const u32 first = tree[id].first, count = tree[id].count;
    auto draw = [&](u32 skip) {
        u32 best = first;
        float top = -1e9f;
        for (u32 c = first; c < first + count; c++) {
            if (c == skip) continue;
            const float v = -tree[c].value + (tree[c].spread > 0 ? tree[c].spread * gauss() : 0);
            if (v > top) top = v, best = c;
        }
        return best;
    };
    const u32 a = draw(~0u);
    return at_root && count > 1 && (rng.next() & 1) ? draw(a) : a;
}

// Probability that `best` really is the best move, taking each rival separately.
double BeliefSearch::certainty(u32 best) {
    double p = 1;
    for (u32 c = tree[0].first; c < tree[0].first + tree[0].count; c++) {
        if (c == best) continue;
        const double s = std::hypot(tree[c].spread, tree[best].spread);
        const double lead = tree[c].value - tree[best].value;
        p *= s < 1e-9 ? lead >= 0 : normal_cdf(lead / s);
    }
    return p;
}

BeliefResult BeliefSearch::think(const Position& root, const std::vector<u64>& keys, u64 nodes, i64 ms, double sure_enough, const std::atomic<bool>& halt) {
    BeliefResult result;
    const auto start = std::chrono::steady_clock::now();
    auto spent = [&] {
        const double t = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        return nodes ? double(used) / double(nodes) : t / double(std::max<i64>(ms, 1));
    };
    tree.clear();
    tree.emplace_back();
    tree[0].pos = root;
    path = keys;
    game_keys = keys.size();
    used = 0;
    shared.tt.new_search();

    // Begin with ordinary searches of growing size, until the first share of the budget is gone.
    u64 size = u64(settings.look);
    do look(0, size), size *= 2;
    while (spent() * 1000 * 2.5 < settings.first && !halt);
    if (!tree[0].reply) return result;
    result.best = tree[0].reply;
    if (tree[0].state != SETTLED) {
        open(0);
        int idle = 0;
        std::vector<u32> line;
        while (spent() < 1 && !halt && idle < 64) {
            line.assign(1, 0);
            path.resize(game_keys);
            u32 id = 0;
            while (tree[id].state == OPEN) {
                id = pick(id, id == 0);
                line.push_back(id);
                path.push_back(tree[id].pos.key);
                if (tree[id].state == SEEN && tree[id].looked * 2 > u32(settings.open_at)) open(id), settle(id);
            }
            if (tree[id].state == SETTLED) {
                idle++;
                continue;
            }
            idle = 0;
            u64 budget = std::max<u64>(settings.look, tree[id].looked * 2);
            if (nodes) budget = std::min<u64>(budget, nodes > used ? std::max<u64>(nodes - used, 50) : 50);
            look(id, budget);
            result.looks++;
            result.depth = std::max(result.depth, int(line.size()) - 1);
            for (size_t i = line.size(); i-- > 0;) {
                tree[line[i]].visits++;
                if (tree[line[i]].state == OPEN) settle(line[i]);
            }
            if (sure_enough < 1 && result.looks % 16 == 0) {
                u32 best = tree[0].first;
                for (u32 c = best; c < tree[0].first + tree[0].count; c++) if (tree[c].value < tree[best].value) best = c;
                if (certainty(best) > sure_enough) break;
            }
        }
        // Choose the move that is best even if its value turns out somewhat worse than believed.
        u32 best = ~0u;
        float top = -1e9f;
        for (u32 c = tree[0].first; c < tree[0].first + tree[0].count; c++) {
            if (!tree[c].visits && tree[c].state != SETTLED && tree[c].move != result.best) continue;
            const float v = -tree[c].value - tree[c].spread * float(settings.doubt_choice) / 1000;
            if (v > top) top = v, best = c;
        }
        result.best = tree[best].move;
        result.score = to_cp(-tree[best].value);
        result.sure = certainty(best);
    } else {
        result.score = to_cp(tree[0].value);
        result.sure = 1;
    }
    result.nodes = used;
    return result;
}
