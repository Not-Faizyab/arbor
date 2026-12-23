// An experimental search with no depth and no alpha-beta at its core.
//
// Every position in the tree carries a belief: a value and how uncertain that value is. The search repeatedly draws a
// plausible value for every move from its belief, follows the move that comes out best, and at the end of that line
// looks more closely. Lines are therefore examined exactly as often as they might matter to the decision: a move that
// is certainly bad is never looked at again, and neither is one that is certainly best. Thinking can stop as soon as
// no further look is likely to change the choice.
//
// Beliefs are not guesses: their widths come from the network's own prediction of its error and from the move
// predictor, both measured against long searches.
//
// Looking closely at a position means a short ordinary search from it. All of these share one hash table.
#pragma once
#include <atomic>
#include <vector>

#include "search.h"

struct BeliefSettings {
    int look = 800;          // positions in the first look at a move; each further look takes twice as many
    int open_at = 16000;     // once a look would take more than this, look at the replies one by one instead
    int width = 1000;        // scales every uncertainty, in 1/1000
    int optimism = 200;      // how much the chance of finding something better counts towards a value, in 1/1000
    int first = 150;         // share of the budget spent on one ordinary search first, in 1/1000
    int doubt_choice = 500;  // how much uncertainty counts against a move in the final choice, in 1/1000
};

struct BeliefResult {
    Move best{};
    int score = 0;       // centipawns
    double sure = 0;     // probability that the choice is right, by the search's own beliefs
    u64 nodes = 0;
    int looks = 0, depth = 0;
};

class BeliefSearch {
public:
    BeliefSearch(Shared& shared, Worker& worker) : shared(shared), worker(worker), rng(1) {}
    // Stops after `nodes` positions if set, else after `ms` milliseconds; sooner if the choice is `sure_enough`.
    BeliefResult think(const Position& root, const std::vector<u64>& keys, u64 nodes, i64 ms, double sure_enough, const std::atomic<bool>& halt);
    BeliefSettings settings;

private:
    enum State : u8 { UNSEEN, SEEN, OPEN, SETTLED };
    struct Node {
        Position pos;
        Move move{}, reply{};  // the move that led here, and the best answer known
        u32 first = 0;
        u16 count = 0;
        State state = UNSEEN;
        u32 visits = 0, looked = 0;
        float value = 0, spread = 0;  // for the side to move here, from -1 (lost) to 1 (won)
    };
    float gauss();
    void look(u32 id, u64 budget);
    void open(u32 id);
    void settle(u32 id);  // recompute an open position's belief from its moves
    u32 pick(u32 id, bool at_root);
    double certainty(u32 best);

    Shared& shared;
    Worker& worker;
    Rng rng;
    std::vector<Node> tree;
    std::vector<u64> path;
    size_t game_keys = 0;
    u64 used = 0;
};
