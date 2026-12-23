// UCI front end for the field engine.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <iostream>
#include <sstream>

#include "field.h"

static std::string name_of(Move m) { return move_name(m); }

int main() {
    init_bitboards();
    field::Settings set;
    int threads = 1;
    Position pos = *Position::from_fen(Position::START_FEN);
    std::vector<u64> keys{pos.key};
    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream in(line);
        std::string cmd, w;
        in >> cmd;
        if (cmd == "uci") puts("id name Field 0.1\nid author Faizyab\noption name Hash type spin default 1 min 1 max 1024\noption name Threads type spin default 1 min 1 max 64\noption name Horizon type spin default 10 min 2 max 24\noption name Rounds type spin default 14 min 2 max 200\noption name King type spin default 100 min 0 max 1000\noption name Damping type spin default 50 min 0 max 95\noption name Share type spin default 100 min 0 max 100\noption name Heat type spin default 25 min 1 max 500\nuciok");
        else if (cmd == "isready") puts("readyok");
        else if (cmd == "setoption") {
            std::string name; int v = 0;
            in >> w >> name >> w >> v;
            if (name == "Threads") threads = v;
            if (name == "Horizon") set.horizon = v;
            if (name == "Rounds") set.rounds = v;
            if (name == "King") set.king = float(v) / 10;
            if (name == "Share") set.share = float(v) / 100;
            if (name == "Damping") set.damping = float(v) / 100;
            if (name == "Heat") set.heat = float(v) / 100;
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
                    for (Move m : l) if (name_of(m) == w) { pos.make(m); break; }
                    keys.push_back(pos.key);
                }
            } else puts("info string invalid position");
        } else if (cmd == "go" || cmd == "look") {
            const auto t0 = std::chrono::steady_clock::now();
            const auto all = field::consider(pos, keys, set, threads);
            const int ms = int(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            if (cmd == "look") for (size_t i = 0; i < std::min<size_t>(all.size(), 6); i++) printf("  %s %+.2f\n", name_of(all[i].move).c_str(), all[i].balance);
            if (all.empty()) puts("bestmove 0000");
            else printf("info depth %d score cp %d nodes %zu time %d pv %s\nbestmove %s\n", set.horizon, int(std::clamp(all[0].balance, -300.0f, 300.0f) * 100), all.size(), ms, name_of(all[0].move).c_str(), name_of(all[0].move).c_str());
        } else if (cmd == "quit") break;
        fflush(stdout);
    }
}
