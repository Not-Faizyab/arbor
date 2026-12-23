// An engine that dreams: no search tree, no alpha-beta, no neural network, no trained numbers.
//
// To choose a move it plays thousands of short imaginary games against itself, and learns from them while they last.
// What it learns is a small language model of this position. Moves are the words and games are the sentences: for each
// run of up to three preceding moves it remembers how well each next move turned out. Where it has seen little, it
// falls back on shorter runs, the way language models back off to shorter word groups, and in the end on the rules of
// capture. Positions are never stored; only habits are.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <memory>
#include <sstream>
#include <thread>
#include <vector>

#include "../src/position.h"

namespace {

struct Settings {
    int dreams = 20000, length = 10;
    float heat = 0.12f;    // how adventurous the dreams are, as a share of a full win
    float trust = 6;       // sightings needed before a longer run of moves counts as much as shorter ones
    float forget = 0.01f;  // habits lean towards recent dreams at least this much, because both sides keep improving
    int threads = 1;
};

constexpr int ORDERS = 4;
constexpr size_t SLOTS = 1 << 20;
struct Habit { float worth = 0, seen = 0; };

float outcome(int pawns) { return std::tanh(float(pawns) / 400); }  // from material, in centipawns

int material(const Position& p, Color c) {
    int n = 0;
    for (int t = PAWN; t < KING; t++) n += SEE_VALUE[t] * popcount(p.pieces(c, PieceType(t)));
    return n;
}

struct Dreamer {
    Rng rng;
    std::vector<Habit> habit[ORDERS];
    explicit Dreamer(u64 seed) : rng(seed) { for (auto& h : habit) h.resize(SLOTS); }

    static u64 word(const Position& p, Move m) { return u64(p.moved(m)) << 12 | u64(m.from_to()) | u64(m.is_promo() ? m.promo() : 0) << 16; }
    static size_t slot(u64 context, u64 w) {
        u64 h = (context ^ w * 0x9E3779B97F4A7C15ull) * 0xBF58476D1CE4E5B9ull;
        return size_t((h ^ (h >> 31)) & (SLOTS - 1));
    }

    // Before anything is learned: what the move wins or risks at once.
    static float instinct(const Position& p, Move m, float now) {
        int gain = SEE_VALUE[p.captured(m)] + (m.is_promo() ? SEE_VALUE[m.promo()] - 100 : 0);
        if (p.threats & bb(m.to())) gain -= p.see_ge(m, 0) ? 0 : std::min(SEE_VALUE[type_of(p.moved(m))], 500);
        else if (!gain && (p.threats & bb(m.from())) && type_of(p.moved(m)) != PAWN) gain += 30;
        return std::tanh(std::atanh(std::clamp(now, -0.999f, 0.999f)) + float(gain) / 400);
    }

    // Plays one imaginary game; returns the result for the side to move at the start.
    float dream(const Position& start, const std::vector<u64>& past, const Settings& set, Move* first) {
        Position p = start;
        size_t used[64][ORDERS];
        int n = 0;
        u64 last[3] = {1, 2, 3};
        const Color me = start.stm();
        std::vector<u64> keys(past);
        float result = 0;
        bool ended = false;
        for (; n < set.length; n++) {
            MoveList list;
            generate<ALL>(p, list);
            if (!list.size) { result = p.in_check() ? (p.stm() == me ? -1 : 1) : 0; ended = true; break; }
            if (p.rule50 >= 100 || p.insufficient_material() || std::count(keys.begin(), keys.end(), p.key) >= 3) { ended = true; break; }
            const float now = outcome(material(p, p.stm()) - material(p, ~p.stm()));
            const u64 side = u64(p.stm()) + 1;
            const u64 context[ORDERS] = {side * 0x1234567ull, side ^ last[0] * 0x2545F4914F6CDD1Dull, side ^ last[0] * 0x2545F4914F6CDD1Dull ^ (last[1] * 0x9E6C63D0876A9A47ull << 1),
                                         side ^ last[0] * 0x2545F4914F6CDD1Dull ^ (last[1] * 0x9E6C63D0876A9A47ull << 1) ^ (last[2] * 0xD1342543DE82EF95ull << 2) ^ u64(n) << 50};
            int pick = 0;
            float top = -1e9f;
            for (int i = 0; i < list.size; i++) {
                const u64 w = word(p, list.moves[i]);
                float v = instinct(p, list.moves[i], now);
                for (int o = 0; o < ORDERS; o++) {
                    const Habit& h = habit[o][slot(context[o], w)];
                    // Short runs only hint; long ones, once seen often enough, decide.
                    const float seen = o == 0 ? std::min(h.seen, 3.0f) : o == 1 ? std::min(h.seen, 12.0f) : h.seen;
                    v = (v * set.trust + h.worth * seen) / (set.trust + seen);
                }
                // Drawing with this noise picks each move in proportion to exp(v / heat).
                const float noise = -std::log(-std::log((float(rng.next() >> 40) + 0.5f) / float(1 << 24)));
                const float score = v + set.heat * noise;
                if (score > top) top = score, pick = i;
            }
            const u64 w = word(p, list.moves[pick]);
            for (int o = 0; o < ORDERS; o++) used[n][o] = slot(context[o], w);
            if (n == 0) *first = list.moves[pick];
            last[2] = last[1], last[1] = last[0], last[0] = w;
            p.make(list.moves[pick]);
            keys.push_back(p.key);
        }
        if (!ended) {
            // Waking up in the middle of an exchange would mislead, so play out captures that win something.
            for (int k = 0; k < 8; k++) {
                MoveList list;
                generate<NOISY>(p, list);
                Move best{};
                int most = 0;
                for (Move m : list) {
                    const int gain = SEE_VALUE[p.captured(m)] * 10 - int(type_of(p.moved(m))) + (m.is_promo() ? 9000 : 0);
                    if (gain > most && p.see_ge(m, 1)) most = gain, best = m;
                }
                if (!best) break;
                p.make(best);
            }
            result = outcome(material(p, me) - material(p, ~me));
        }
        // Remember how it went, for the habits of both sides.
        for (int i = 0; i < n; i++) {
            const float r = i & 1 ? -result : result;
            for (int o = 0; o < ORDERS; o++) {
                Habit& h = habit[o][used[i][o]];
                h.seen += 1;
                h.worth += (r - h.worth) * std::max(1 / h.seen, set.forget);
            }
        }
        return result;
    }
};

}  // namespace

int main() {
    init_bitboards();
    Settings set;
    Position pos = *Position::from_fen(Position::START_FEN);
    std::vector<u64> keys{pos.key};
    std::string line;
    auto dreamer = std::make_unique<Dreamer>(1);
    while (std::getline(std::cin, line)) {
        std::istringstream in(line);
        std::string cmd, w;
        in >> cmd;
        if (cmd == "uci") puts("id name Dream 0.1\nid author Faizyab\noption name Hash type spin default 1 min 1 max 1024\noption name Threads type spin default 1 min 1 max 64\noption name Dreams type spin default 20000 min 1 max 100000000\noption name Length type spin default 10 min 1 max 60\noption name Heat type spin default 12 min 1 max 200\noption name Trust type spin default 6 min 1 max 1000\nuciok");
        else if (cmd == "isready") puts("readyok");
        else if (cmd == "setoption") {
            std::string name; int v = 0;
            in >> w >> name >> w >> v;
            if (name == "Dreams") set.dreams = v;
            if (name == "Length") set.length = v;
            if (name == "Heat") set.heat = float(v) / 100;
            if (name == "Trust") set.trust = float(v);
        } else if (cmd == "position") {
            std::string fen;
            in >> w;
            if (w == "startpos") fen = Position::START_FEN, in >> w;
            else while (in >> w && w != "moves") fen += w + ' ';
            if (auto p = Position::from_fen(fen)) {
                pos = *p, keys = {pos.key};
                while (in >> w) {
                    MoveList l;
                    generate<ALL>(pos, l);
                    for (Move m : l) if (move_name(m) == w) { pos.make(m); break; }
                    keys.push_back(pos.key);
                }
            }
        } else if (cmd == "go" || cmd == "look") {
            const auto t0 = std::chrono::steady_clock::now();
            for (auto& h : dreamer->habit) std::fill(h.begin(), h.end(), Habit{});
            MoveList list;
            generate<ALL>(pos, list);
            std::vector<double> sum(list.size), count(list.size);
            Settings now = set;
            for (int d = 0; d < set.dreams && list.size > 1; d++) {
                // Dreams grow calmer as habits settle.
                now.heat = set.heat * (1.6f - 1.4f * float(d) / float(set.dreams));
                Move first{};
                const float r = dreamer->dream(pos, keys, now, &first);
                if (d >= set.dreams / 2) for (int i = 0; i < list.size; i++) if (list.moves[i] == first) sum[i] += r, count[i]++;
            }
            std::vector<int> order(list.size);
            for (int i = 0; i < list.size; i++) order[i] = i;
            // The move it kept returning to.
            std::sort(order.begin(), order.end(), [&](int a, int b) { return count[a] > count[b]; });
            const int ms = int(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            if (cmd == "look") for (int k = 0; k < std::min(5, list.size); k++) printf("  %s dreamed %.0f%% of the time, result %+.2f\n", move_name(list.moves[order[k]]).c_str(), 200 * count[order[k]] / set.dreams, sum[order[k]] / std::max(1.0, count[order[k]]));
            if (!list.size) puts("bestmove 0000");
            else {
                const double v = std::clamp(sum[order[0]] / std::max(1.0, count[order[0]]), -0.99, 0.99);
                printf("info depth %d score cp %d nodes %d time %d pv %s\nbestmove %s\n", set.length, int(400 * std::atanh(v)), set.dreams, ms, move_name(list.moves[order[0]]).c_str(), move_name(list.moves[order[0]]).c_str());
            }
        } else if (cmd == "quit") break;
        fflush(stdout);
    }
}
