#include "fortress.h"

#include <algorithm>
#include <cstring>
#include <unordered_map>

namespace {

using Id = u32;
constexpr Id NONE_ID = ~0u;

bool same_state(const Position& a, const Position& b) {
    return a.key == b.key && a.stm_ == b.stm_ && a.castling == b.castling && a.ep == b.ep && !std::memcmp(a.board, b.board, 64);
}

int material(const Position& p, Color c) {
    constexpr int VALUE[5] = {1, 3, 3, 5, 9};
    int n = 0;
    for (int t = PAWN; t < KING; t++) n += VALUE[t] * popcount(p.pieces(c, PieceType(t)));
    return n;
}

// The attacker can never give mate from here, whatever both sides do.
bool cannot_lose(const Position& p, Color attacker) {
    return p.colors[attacker] == p.pieces(attacker, KING) || p.insufficient_material();
}

// Optimistic local fixed point. Every position is presumed safe until shown lost. A defender position leans on
// one chosen reply; when that reply falls, it switches to the next. An attacker position falls as soon as any
// successor does. If nothing is left to look at and the root still stands, the surviving choices form a closed set.
class Prover {
    struct Node {
        Position pos;
        Id parents = NONE_ID;  // list of positions that rely on this one
        Id choice = NONE_ID;   // defender positions: the successor relied on
        Move reply{};
        bool expanded = false, lost = false, final = false, queued = false;
        std::vector<Move> options;  // defender positions: replies not tried yet
    };
    struct Link { Id parent, next; };

    const Color defender, attacker;
    const ProofLimits limits;
    int allowed_deficit = 0, fewest_men = 0;
    std::vector<Node> nodes;
    std::vector<Link> links;
    std::vector<Id> work, fallen;
    std::vector<Id> table;  // open addressing on the position key
    std::unordered_map<u64, u32> setups;  // how often each arrangement of the defender's men has been used

    void grow_table() {
        std::vector<Id> old;
        old.swap(table);
        table.assign(std::max<size_t>(1 << 12, old.size() * 2), NONE_ID);
        for (Id id : old)
            if (id != NONE_ID) table[slot_for(nodes[id].pos)] = id;
    }
    size_t slot_for(const Position& p) const {
        size_t i = p.key & (table.size() - 1);
        while (table[i] != NONE_ID && !same_state(nodes[table[i]].pos, p)) i = (i + 1) & (table.size() - 1);
        return i;
    }
    Id find(const Position& p) const { return table[slot_for(p)]; }
    Id intern(const Position& p) {
        size_t i = slot_for(p);
        if (table[i] != NONE_ID) return table[i];
        Id id = Id(nodes.size());
        nodes.emplace_back();
        nodes[id].pos = p;
        table[i] = id;
        if (nodes.size() * 2 > table.size()) grow_table();
        return id;
    }
    u64 setup_key(const Position& p) const {
        u64 h = p.pieces(defender, PAWN) * 0x9E3779B97F4A7C15ull ^ p.non_pawn_key[defender];
        return h ^ (h >> 29);
    }
    void rely(Id child, Id parent) {
        links.push_back({parent, nodes[child].parents});
        nodes[child].parents = Id(links.size() - 1);
        if (!nodes[child].expanded && !nodes[child].queued) nodes[child].queued = true, work.push_back(child);
    }
    void mark_lost(Id id) {
        if (!nodes[id].lost) nodes[id].lost = true, fallen.push_back(id);
    }
    bool too_far_behind(const Position& p) const { return material(p, attacker) - material(p, defender) > allowed_deficit; }
    // Applies the capture limit to a newly met position. True if it is lost.
    bool settled_as_lost(Id id) {
        const Position& p = nodes[id].pos;
        if (nodes[id].expanded || nodes[id].lost) return nodes[id].lost;
        if (popcount(p.occ()) >= fewest_men) return false;
        mark_lost(id);
        return true;
    }

    // Pick the most promising remaining reply: one that closes a loop, else one that keeps to a familiar set-up.
    void choose(Id id) {
        while (!nodes[id].options.empty()) {
            size_t best = 0;
            i64 best_score = -1;
            auto& options = nodes[id].options;
            for (size_t i = 0; i < options.size();) {
                Position next = nodes[id].pos;
                next.make(options[i]);
                Id known = find(next);
                if (known != NONE_ID && nodes[known].lost) {
                    options[i] = options.back();
                    options.pop_back();
                    continue;
                }
                i64 score = 0;
                if (known != NONE_ID) score += i64(1) << 40;
                auto it = setups.find(setup_key(next));
                if (it != setups.end()) score += i64(it->second) << 8;
                // Change nothing unless forced: a capture or pawn move can never be taken back.
                if (next.rule50) score += 200;
                score += 100 + material(next, defender) - material(next, attacker);
                if (score > best_score) best_score = score, best = i;
                i++;
            }
            if (options.empty()) break;
            Move m = options[best];
            options[best] = options.back();
            options.pop_back();
            Position next = nodes[id].pos;
            next.make(m);
            Id child = intern(next);
            if (settled_as_lost(child)) continue;
            if (!nodes[child].expanded && too_far_behind(next)) {
                mark_lost(child);
                continue;
            }
            nodes[id].choice = child, nodes[id].reply = m;
            setups[setup_key(next)]++;
            rely(child, id);
            return;
        }
        nodes[id].choice = NONE_ID;
        mark_lost(id);
    }

    void expand(Id id) {
        nodes[id].expanded = true;
        const Position pos = nodes[id].pos;
        MoveList list;
        generate<ALL>(pos, list);
        if (!list.size) {
            if (pos.in_check() && pos.stm() == defender) mark_lost(id);
            else nodes[id].final = true;
            return;
        }
        if (cannot_lose(pos, attacker)) {
            nodes[id].final = true;
            return;
        }
        if (pos.stm() == defender) {
            nodes[id].options.assign(list.begin(), list.end());
            choose(id);
            return;
        }
        // Quiet attacker moves go on the pile first, so captures and checks are examined first.
        std::vector<std::pair<int, Move>> order;
        for (Move m : list) {
            Position next = pos;
            next.make(m);
            order.push_back({pos.is_noisy(m) * 2 + next.in_check(), m});
        }
        std::stable_sort(order.begin(), order.end(), [](auto& a, auto& b) { return a.first < b.first; });
        for (auto& [w, m] : order) {
            Position next = pos;
            next.make(m);
            Id child = intern(next);
            if (settled_as_lost(child)) {
                mark_lost(id);
                return;
            }
            rely(child, id);
        }
    }

    void settle() {
        while (!fallen.empty()) {
            Id id = fallen.back();
            fallen.pop_back();
            std::vector<Move>().swap(nodes[id].options);
            for (Id l = nodes[id].parents; l != NONE_ID; l = links[l].next) {
                Id parent = links[l].parent;
                if (nodes[parent].lost) continue;
                if (nodes[parent].pos.stm() == attacker) mark_lost(parent);
                else if (nodes[parent].choice == id) choose(parent);
            }
        }
    }
    bool still_needed(Id id) const {
        if (id == 0) return true;
        for (Id l = nodes[id].parents; l != NONE_ID; l = links[l].next) {
            const Node& p = nodes[links[l].parent];
            if (!p.lost && (p.pos.stm() == attacker || p.choice == id)) return true;
        }
        return false;
    }

public:
    Prover(Color d, const ProofLimits& l) : defender(d), attacker(~d), limits(l) { grow_table(); }

    ProofResult run(const Position& root, Certificate* out) {
        ProofResult r;
        allowed_deficit = material(root, attacker) - material(root, defender) + limits.slack;
        fewest_men = popcount(root.occ()) - limits.max_captures;
        intern(root);
        nodes[0].queued = true;
        work.push_back(0);
        while (!work.empty() && !nodes[0].lost) {
            if (r.explored >= limits.max_positions) return r;
            Id id = work.back();
            work.pop_back();
            nodes[id].queued = false;
            if (nodes[id].lost || nodes[id].expanded || !still_needed(id)) continue;
            r.explored++;
            expand(id);
            settle();
        }
        if (nodes[0].lost) {
            r.verdict = ProofResult::FAILED;
            return r;
        }
        r.verdict = ProofResult::PROVEN;

        // Collect just the part of the set that the defender's choices actually need.
        std::vector<char> seen(nodes.size());
        std::vector<Id> queue{0};
        seen[0] = 1;
        for (size_t i = 0; i < queue.size(); i++) {
            const Node& n = nodes[queue[i]];
            if (out) out->entries.push_back({n.pos, n.final || n.pos.stm() == attacker ? NULL_MOVE : n.reply});
            auto visit = [&](Id c) { if (!seen[c]) seen[c] = 1, queue.push_back(c); };
            if (n.final) continue;
            if (n.pos.stm() == defender) {
                visit(n.choice);
            } else {
                MoveList list;
                generate<ALL>(n.pos, list);
                for (Move m : list) {
                    Position next = n.pos;
                    next.make(m);
                    visit(find(next));
                }
            }
        }
        r.closed_size = queue.size();
        return r;
    }
};

}  // namespace

ProofResult prove_hold(const Position& root, Color defender, const ProofLimits& limits, Certificate* out) {
    return Prover(defender, limits).run(root, out);
}

ProofResult prove_hold_stepwise(const Position& root, Color defender, ProofLimits limits, Certificate* out) {
    ProofResult r;
    size_t explored = 0;
    for (int captures : {0, 1, 2, 4, 6}) {
        limits.max_captures = captures;
        if (out) out->entries.clear();
        r = prove_hold(root, defender, limits, out);
        explored += r.explored;
        if (r.verdict == ProofResult::PROVEN || r.verdict == ProofResult::OUT_OF_BUDGET) break;
    }
    r.explored = explored;
    return r;
}

bool check_certificate(const Certificate& c, const Position& root, Color defender, std::string* why) {
    auto fail = [&](const std::string& s) {
        if (why) *why = s;
        return false;
    };
    // Compare positions by the first four fields of their FEN: placement, side to move, castling, en passant.
    auto name = [](const Position& p) {
        std::string f = p.fen();
        size_t at = 0;
        for (int i = 0; i < 4; i++) at = f.find(' ', at) + 1;
        return f.substr(0, at);
    };
    if (c.entries.empty() || name(c.entries[0].pos) != name(root)) return fail("does not start from the position asked about");
    std::unordered_map<std::string, bool> in_set;
    for (auto& e : c.entries) in_set[name(e.pos)] = true;
    for (auto& e : c.entries) {
        MoveList list;
        generate<ALL>(e.pos, list);
        if (!list.size) {
            if (e.pos.in_check() && e.pos.stm() == defender) return fail("defender is checkmated in " + e.pos.fen());
            continue;
        }
        if (popcount(e.pos.colors[~defender]) == 1 || e.pos.insufficient_material()) continue;
        if (e.pos.stm() == defender) {
            if (!list.contains(e.reply)) return fail("illegal reply in " + e.pos.fen());
            Position next = e.pos;
            next.make(e.reply);
            if (!in_set.count(name(next))) return fail("reply leaves the set in " + e.pos.fen());
        } else {
            for (Move m : list) {
                Position next = e.pos;
                next.make(m);
                if (!in_set.count(name(next))) return fail("attacker escapes with " + move_name(m) + " in " + e.pos.fen());
            }
        }
    }
    return true;
}
