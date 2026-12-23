// Shared hash table. Threads race on it without locks; every move read from it is checked for legality.
#pragma once
#include <algorithm>
#include <cstring>

#include "memory.h"
#include "types.h"

enum Bound : u8 { NONE = 0, UPPER = 1, LOWER = 2, EXACT = 3 };

struct TTEntry {
    u16 key = 0, move = 0;
    i16 score = 0, eval = 0;
    u8 depth = 0;  // plus one; 0 marks an empty entry
    u8 info = 0;  // bound: bits 0-1, pv: bit 2, generation: bits 3-7

    Bound bound() const { return Bound(info & 3); }
    bool pv() const { return info & 4; }
    int age(u8 gen) const { return (gen - (info >> 3)) & 31; }
};

struct TTHit {
    bool found = false;
    TTEntry* slot = nullptr;
    Move move{};
    int score = NO_SCORE, eval = NO_SCORE, depth = -1;
    Bound bound = NONE;
    bool pv = false;
    int doubt = 0;  // how far off the evaluation is likely to be, in steps of DOUBT_STEP
};
constexpr int DOUBT_STEP = 12, DOUBT_MAX = 31;

class TT {
    struct alignas(32) Bucket { TTEntry e[3]; u16 doubts; };  // five bits of doubt for each entry
    static_assert(sizeof(Bucket) == 32);
    Block<Bucket> table;
    size_t buckets = 0;
    u8 gen = 0;

    Bucket& bucket(u64 key) { return table.get()[size_t((unsigned __int128)key * buckets >> 64)]; }

public:
    explicit TT(size_t mb = 16) { resize(mb); }
    void resize(size_t mb) {
        table.reset();  // free the old one first
        buckets = mb * 1024 * 1024 / sizeof(Bucket);
        table = allocate_block<Bucket>(buckets);
    }
    void clear() { std::memset(static_cast<void*>(table.get()), 0, buckets * sizeof(Bucket)); gen = 0; }
    void new_search() { gen = (gen + 1) & 31; }
    void prefetch(u64 key) { __builtin_prefetch(&bucket(key)); }

    TTHit probe(u64 key, int ply) {
        Bucket& b = bucket(key);
        TTHit h;
        for (TTEntry& e : b.e)
            if (e.key == u16(key) && e.depth) {
                h.found = true, h.slot = &e;
                h.move = Move(e.move), h.eval = e.eval, h.depth = e.depth - 1, h.bound = e.bound(), h.pv = e.pv();
                h.doubt = (b.doubts >> (5 * (&e - b.e))) & 31;
                h.score = e.score;
                if (h.bound == NONE) h.score = NO_SCORE;
                else if (h.score >= MATE_BOUND) h.score -= ply;
                else if (h.score <= -MATE_BOUND) h.score += ply;
                return h;
            }
        h.slot = &b.e[0];
        for (TTEntry& e : b.e)
            if (e.depth - 4 * e.age(gen) < h.slot->depth - 4 * h.slot->age(gen)) h.slot = &e;
        return h;
    }

    void store(const TTHit& h, u64 key, int ply, Move m, int score, int eval, int doubt, int depth, Bound bound, bool pv) {
        TTEntry& e = *h.slot;
        bool same = e.key == u16(key);
        if (m || !same) e.move = m.v;
        if (bound != EXACT && same && e.age(gen) == 0 && depth + 4 + 2 * pv < e.depth - 1) return;
        if (score != NO_SCORE) score = score >= MATE_BOUND ? score + ply : score <= -MATE_BOUND ? score - ply : score;
        e.key = u16(key), e.score = i16(score), e.eval = i16(eval), e.depth = u8(std::max(depth, 0) + 1);
        e.info = u8(bound | (pv << 2) | (gen << 3));
        Bucket& b = *reinterpret_cast<Bucket*>(reinterpret_cast<uintptr_t>(&e) & ~uintptr_t(sizeof(Bucket) - 1));
        const int shift = 5 * int(&e - b.e);
        b.doubts = u16((b.doubts & ~(31 << shift)) | (doubt << shift));
    }

    int permill_full() const {
        int n = 0;
        for (int i = 0; i < 1000; i++) n += table.get()[i].e[0].info & 3 && table.get()[i].e[0].age(gen) == 0;
        return n;
    }
};
