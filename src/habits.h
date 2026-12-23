// What the engine learns from dreams: how well a move tends to work after the last few moves.
//
// Moves are treated like words. For each run of one, two or three preceding moves this remembers the average result of
// each next move, and falls back on shorter runs where it has seen little, as language models back off to shorter word
// groups. It never stores positions, so what is learned in one line helps in every line where the same moves recur.
#pragma once
#include <algorithm>
#include <cmath>
#include <vector>

#include "position.h"

struct Habits {
    static constexpr int ORDERS = 3;
    static constexpr size_t SLOTS = 1 << 18;
    struct Entry { float worth = 0, seen = 0; };
    using Slots = size_t[ORDERS];

    // The words before a move, latest first; 0 where there is none.
    struct Context {
        u64 key[ORDERS];
        Context(Color side, u32 last, u32 before, u32 earlier) {
            const u64 a = u64(side + 1) * 0x9E3779B97F4A7C15ull ^ last * 0x2545F4914F6CDD1Dull;
            const u64 b = a ^ (before * 0x9E6C63D0876A9A47ull << 1);
            key[0] = a, key[1] = b ^ 0x5555, key[2] = b ^ (earlier * 0xD1342543DE82EF95ull << 2) ^ 0xAAAA;
        }
    };

    Habits() { for (auto& t : table) t.resize(SLOTS); }
    void clear() { for (auto& t : table) std::fill(t.begin(), t.end(), Entry{}); }

    static u32 word(Piece pc, Move m) { return m ? u32(m.v) << 4 | u32(pc) | 1u << 20 : 0; }
    static void slots(const Context& c, u32 word, Slots out) {
        for (int o = 0; o < ORDERS; o++) {
            u64 h = (c.key[o] ^ word * 0xBF58476D1CE4E5B9ull) * 0x94D049BB133111EBull;
            out[o] = size_t(h >> 46);
        }
    }
    // Expected result of a move for the side making it, from -1 to 1, starting from a first guess.
    float worth(const Slots s, float guess, float trust) const {
        for (int o = 0; o < ORDERS; o++) {
            const Entry& e = table[o][s[o]];
            const float seen = o == 0 ? std::min(e.seen, 12.0f) : e.seen;  // short runs only hint
            guess = (guess * trust + e.worth * seen) / (trust + seen);
        }
        return guess;
    }
    void learn(const Slots s, float result, float weight = 1) {
        for (int o = 0; o < ORDERS; o++) {
            Entry& e = table[o][s[o]];
            e.seen += weight;
            e.worth += (result - e.worth) * std::max(weight / e.seen, 0.01f);
        }
    }

private:
    std::vector<Entry> table[ORDERS];
};
static_assert(Habits::SLOTS == 1ull << (64 - 46));

// A score as an expected result from -1 to 1, and as centipawns again.
inline float as_result(int cp) { return float(2 / (1 + std::exp(-std::clamp(cp, -4000, 4000) / 400.0)) - 1); }
