// UCI front end and command-line tools.
#include <cstdio>
#include <algorithm>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <thread>

#include "belief.h"
#include "datagen.h"
#include "eval.h"
#include "fortress.h"
#include "search.h"

namespace {

const char* const BENCH[] = {
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P1B2/2PBPN2/PP1N1PPP/R2QK2R w KQ - 4 8",
    "r2q1rk1/1b1nbppp/pp1ppn2/8/2PQP3/1PN2NP1/PB3PBP/R3R1K1 w - - 0 13",
    "2r2rk1/1bqnbppp/p2ppn2/1p6/3NPP2/1BN1B3/PPPQ2PP/3R1RK1 w - - 4 14",
    "r1b2rk1/2q1bppp/p2ppn2/1p4P1/3QPP2/2N1B3/PPP4P/2KR1B1R b - - 0 14",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "8/5pk1/4p1p1/3pP2p/1r1P1P1P/2R3P1/6K1/8 w - - 3 42",
    "4r1k1/1p3pp1/p1p2n1p/3p4/3P1P2/2NBr1P1/PP4KP/3RR3 b - - 2 24",
    "8/8/1p1k4/p1p1p1p1/P1P1P1P1/1P1K4/8/8 w - - 0 1",
    "3r2k1/pp3ppp/2n5/2bN1b2/8/2P2N2/PP3PPP/R1B3K1 w - - 1 18",
    "6k1/5ppp/8/3Q4/8/2q5/5PPP/6K1 w - - 0 1",
    "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/2P2N2/PP1P1PPP/RNBQK2R w KQkq - 1 5",
    "8/8/4kpp1/3p1b2/p6P/2B5/6P1/6K1 b - - 0 47",
};

struct Engine {
    Shared shared{16};
    std::vector<std::unique_ptr<Worker>> workers;
    std::thread main;
    Position pos = *Position::from_fen(Position::START_FEN);
    std::vector<u64> keys{pos.key};
    int overhead = 10;
    bool use_belief = false;
    int sure = 995;  // stop thinking when this sure of the move, in 1/1000 (on the clock only)
    std::atomic<bool> halted{false};
    std::unique_ptr<BeliefSearch> belief;
    BeliefSettings belief_settings;

    Engine() { set_threads(1); }
    ~Engine() { halt(); }
    void set_threads(int n) {
        workers.clear();
        for (int i = 0; i < n; i++) workers.push_back(std::make_unique<Worker>(shared, i));
    }
    void halt() {
        halted = true;
        shared.stop = true;
        if (main.joinable()) main.join();
    }
    void new_game() {
        halt();
        shared.tt.clear();
        for (auto& w : workers) w->clear();
    }
    void go(const Limits& limits) {
        if (main.joinable()) main.join();
        shared.begin(limits, pos.stm(), overhead);
        halted = false;
        if (use_belief) {
            // The soft limit is what an ordinary search aims for; this one can stop anywhere, so it may use a bit more.
            const i64 ms = limits.movetime ? shared.hard_ms : shared.soft_ms ? std::min<i64>(shared.soft_ms * 5 / 4, shared.hard_ms) : 5000;
            main = std::thread([this, limits, ms] {
                workers[0]->quiet = true;
                BeliefSearch search(shared, *workers[0]);
                search.settings = belief_settings;
                const BeliefResult r = search.think(pos, keys, limits.nodes, ms, limits.nodes ? 2.0 : sure / 1000.0, halted);
                workers[0]->quiet = false;
                printf("info depth %d score cp %d nodes %llu string %d looks, %.0f%% sure\n", std::max(1, r.depth), r.score, (unsigned long long)r.nodes, r.looks, 100 * r.sure);
                printf("bestmove %s\n", move_name(r.best).c_str());
                fflush(stdout);
            });
            return;
        }
        main = std::thread([this, limits] {
            std::vector<std::thread> helpers;
            for (size_t i = 1; i < workers.size(); i++) helpers.emplace_back([this, i] { workers[i]->think(pos, keys); });
            SearchResult r = workers[0]->think(pos, keys, &workers);
            // UCI forbids answering an infinite search before "stop".
            while (limits.infinite && !shared.stop) std::this_thread::sleep_for(std::chrono::milliseconds(2));
            shared.stop = true;
            for (auto& t : helpers) t.join();
            printf("bestmove %s\n", move_name(r.best).c_str());
            fflush(stdout);
        });
    }
};

Move parse_move(const Position& pos, const std::string& text) {
    MoveList list;
    generate<ALL>(pos, list);
    for (Move m : list)
        if (move_name(m) == text) return m;
    return NULL_MOVE;
}

void set_position(Engine& e, std::istringstream& in) {
    std::string word, fen;
    in >> word;
    if (word == "startpos") {
        fen = Position::START_FEN;
        in >> word;
    } else if (word == "fen") {
        while (in >> word && word != "moves") fen += word + ' ';
    }
    auto pos = Position::from_fen(fen);
    if (!pos) {
        puts("info string invalid position");
        return;
    }
    e.pos = *pos;
    e.keys = {e.pos.key};
    while (in >> word) {
        Move m = parse_move(e.pos, word);
        if (!m) {
            printf("info string illegal move %s\n", word.c_str());
            return;
        }
        e.pos.make(m);
        e.keys.push_back(e.pos.key);
    }
}

void bench(Engine& e, int depth) {
    u64 nodes = 0;
    auto t0 = std::chrono::steady_clock::now();
    e.new_game();
    for (const char* fen : BENCH) {
        Position pos = *Position::from_fen(fen);
        Limits limits;
        limits.depth = depth;
        e.shared.begin(limits, pos.stm(), 0);
        e.workers[0]->quiet = true;
        e.workers[0]->think(pos, {pos.key});
        nodes += e.workers[0]->nodes();
    }
    e.workers[0]->quiet = false;
    double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("%llu nodes %.0f nps\n", (unsigned long long)nodes, nodes / s);
}

void set_option(Engine& e, std::istringstream& in) {
    std::string word, name, value;
    in >> word;
    while (in >> word && word != "value") name += (name.empty() ? "" : " ") + word;
    std::getline(in >> std::ws, value);
    if (name == "Hash") e.shared.tt.resize(size_t(std::clamp(atoi(value.c_str()), 1, 65536)));
    else if (name == "Threads") e.set_threads(std::clamp(atoi(value.c_str()), 1, 256));
    else if (name == "Belief") e.use_belief = value == "true";
    else if (name == "Sure") e.sure = atoi(value.c_str());
    else if (name == "Look") e.belief_settings.look = atoi(value.c_str());
    else if (name == "Open") e.belief_settings.open_at = atoi(value.c_str());
    else if (name == "Width") e.belief_settings.width = atoi(value.c_str());
    else if (name == "Optimism") e.belief_settings.optimism = atoi(value.c_str());
    else if (name == "First") e.belief_settings.first = atoi(value.c_str());
    else if (name == "Caution") e.belief_settings.doubt_choice = atoi(value.c_str());
    else if (name == "Move Overhead") e.overhead = std::clamp(atoi(value.c_str()), 0, 5000);
    else if (name == "EvalFile") {
        if (value == "<embedded>") nnue::init(), policy::init();
        else if (!nnue::load(value)) printf("info string cannot load network %s\n", value.c_str());
        if (value != "<embedded>") policy::load("");  // it only fits the network it was made for
        e.new_game();
    } else if (name == "PolicyFile") {
        if (!policy::load(value)) printf("info string cannot load move predictor %s\n", value.c_str());
        e.new_game();
    }
#ifdef ARBOR_TUNE
#define X(field, start, low, high) else if (name == #field) for (auto& w : e.workers) { SearchParams p = w->prm; p.field = atoi(value.c_str()); w->set_params(p); }
    ARBOR_PARAMS(X)
#undef X
#endif
    else printf("info string unknown option %s\n", name.c_str());
}

void uci() {
    Engine e;
    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream in(line);
        std::string cmd;
        in >> cmd;
        if (cmd == "uci") {
            puts("id name Arbor " ARBOR_VERSION "\nid author Faizyab\n"
                 "option name Hash type spin default 16 min 1 max 65536\n"
                 "option name Threads type spin default 1 min 1 max 256\n"
                 "option name Move Overhead type spin default 10 min 0 max 5000\n"
                 "option name Belief type check default false\noption name Sure type spin default 995 min 500 max 1000\n"
                 "option name Look type spin default 800 min 50 max 100000\noption name Width type spin default 1000 min 10 max 10000\n"
                 "option name Open type spin default 16000 min 1 max 100000000\n"
                 "option name Optimism type spin default 200 min 0 max 1000\noption name First type spin default 150 min 0 max 1000\n"
                 "option name Caution type spin default 500 min 0 max 3000\n"
                 "option name EvalFile type string default <embedded>\n"
                 "option name PolicyFile type string default <embedded>");
#ifdef ARBOR_TUNE
#define X(field, start, low, high) printf("option name %s type spin default %d min %d max %d\n", #field, start, low, high);
            ARBOR_PARAMS(X)
#undef X
#endif
            puts("uciok");
        } else if (cmd == "isready") puts("readyok");
        else if (cmd == "ucinewgame") e.new_game();
        else if (cmd == "position") e.halt(), set_position(e, in);
        else if (cmd == "setoption") e.halt(), set_option(e, in);
        else if (cmd == "stop") e.halt();
        else if (cmd == "quit") break;
        else if (cmd == "go") {
            Limits l;
            std::string w;
            int perft_depth = 0;
            while (in >> w) {
                if (w == "wtime") in >> l.time[WHITE], l.time[WHITE] = std::max<i64>(l.time[WHITE], 1);
                else if (w == "btime") in >> l.time[BLACK], l.time[BLACK] = std::max<i64>(l.time[BLACK], 1);
                else if (w == "winc") in >> l.inc[WHITE];
                else if (w == "binc") in >> l.inc[BLACK];
                else if (w == "movestogo") in >> l.movestogo;
                else if (w == "movetime") in >> l.movetime;
                else if (w == "depth") in >> l.depth, l.depth = std::max(1, l.depth);
                else if (w == "nodes") in >> l.nodes;
                else if (w == "infinite") l.infinite = true;
                else if (w == "perft") in >> perft_depth;
            }
            e.halt();
            if (perft_depth) {
                u64 total = 0;
                MoveList list;
                generate<ALL>(e.pos, list);
                for (Move m : list) {
                    Position next = e.pos;
                    next.make(m);
                    u64 n = perft_depth > 1 ? perft(next, perft_depth - 1) : 1;
                    printf("%s: %llu\n", move_name(m).c_str(), (unsigned long long)n);
                    total += n;
                }
                printf("\nNodes searched: %llu\n", (unsigned long long)total);
            } else e.go(l);
        } else if (cmd == "d") puts(e.pos.fen().c_str());
        else if (cmd == "eval") {
            auto stack = std::make_unique<nnue::Accumulator>();
            stack->ready[0] = stack->ready[1] = false;
            auto cache = std::make_unique<nnue::Cache>();
            cache->clear();
            printf("hand %d", hand_eval(e.pos));
            if (nnue::available()) printf(" network %d", nnue::evaluate(e.pos, stack.get(), 0, *cache));
            puts("");
        } else if (cmd == "prove") {
            // prove [positions per attempt] [file for the certificate]
            e.halt();
            ProofLimits limits;
            std::string path;
            if (!(in >> limits.max_positions)) in.clear();
            in >> path;
            for (Color side : {WHITE, BLACK}) {
                Certificate c;
                ProofResult r = prove_hold_stepwise(e.pos, side, limits, &c);
                const char* who = side == WHITE ? "White" : "Black";
                if (r.verdict != ProofResult::PROVEN || !check_certificate(c, e.pos, side)) {
                    printf("%s: no proof found (%zu positions examined)\n", who, r.explored);
                    continue;
                }
                printf("%s cannot lose: proven with a closed set of %zu positions\n", who, r.closed_size);
                if (path.empty()) continue;
                std::ofstream out(path);
                out << (side == WHITE ? "white" : "black") << '\n';
                for (auto& entry : c.entries) out << entry.pos.fen() << " | " << (entry.reply ? move_name(entry.reply) : "-") << '\n';
            }
        } else if (cmd == "bench") {
            int depth = 13;
            in >> depth;
            bench(e, depth);
        } else if (!cmd.empty()) printf("info string unknown command %s\n", cmd.c_str());
        fflush(stdout);
    }
}

int datagen(int argc, char** argv) {
    GenOptions opt;
    std::map<std::string, std::string> args;
    for (int i = 2; i < argc; i++) {
        std::string a = argv[i];
        size_t eq = a.find('=');
        if (eq == std::string::npos) return fprintf(stderr, "expected name=value, got %s\n", argv[i]), 1;
        args[a.substr(0, eq)] = a.substr(eq + 1);
    }
    for (auto& [k, v] : args) {
        if (k == "out") opt.out = v;
        else if (k == "threads") opt.threads = std::stoi(v);
        else if (k == "positions") opt.positions = std::stoull(v);
        else if (k == "nodes") opt.nodes = std::stoull(v);
        else if (k == "seed") opt.seed = std::stoull(v);
        else if (k == "seconds") opt.seconds = std::stoi(v);
        else if (k == "net") {
            if (!nnue::load(v)) return fprintf(stderr, "cannot load network %s\n", v.c_str()), 1;
        } else return fprintf(stderr, "unknown setting %s\n", k.c_str()), 1;
    }
    if (opt.out.empty()) return fputs("usage: arbor datagen out=FILE [threads=4] [positions=N] [nodes=1500] [seed=1] [seconds=S] [net=FILE|hand]\n", stderr), 1;
    return generate_data(opt);
}

}  // namespace

int main(int argc, char** argv) {
    init_bitboards();
    init_eval();
    nnue::init();
    policy::init();
    std::string cmd = argc > 1 ? argv[1] : "";
    if (cmd == "bench") {
        Engine e;
        bench(e, argc > 2 ? atoi(argv[2]) : 13);
    } else if (cmd == "datagen") {
        return datagen(argc, argv);
    } else {
        uci();
    }
}
