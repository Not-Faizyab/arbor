#include "search.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

#include "eval.h"

namespace {

constexpr int HIST_MAX = 16384, CORR_MAX = 1024;

void nudge(i16& h, int bonus, int max) { h = i16(h + bonus - h * std::abs(bonus) / max); }

constexpr int mated_in(int ply) { return -MATE + ply; }

}  // namespace

void Shared::begin(const Limits& l, Color stm, int overhead_ms) {
    limits = l;
    stop = false;
    start = std::chrono::steady_clock::now();
    soft_ms = hard_ms = 0;
    if (l.movetime) {
        soft_ms = 1 << 30;
        hard_ms = std::max<i64>(1, l.movetime - overhead_ms);
    } else if (l.time[stm] > 0) {
        i64 left = std::max<i64>(1, l.time[stm] - overhead_ms);
        double share = l.movestogo ? 1.0 / std::min(l.movestogo + 1, 30) : 0.042;
        double base = left * share + l.inc[stm] * 0.78;
        soft_ms = std::max<i64>(1, i64(std::min(base * 0.72, left * 0.5)));
        hard_ms = std::max<i64>(1, i64(std::min(base * 3.2, left * 0.65)));
    }
    tt.new_search();
}

// Hands out moves in the order they should be tried, generating them only when needed.
class MovePicker {
    static constexpr float CLAMP = 4;
    enum Stage { HASH, GEN_NOISY, GOOD_NOISY, KILLER, GEN_QUIET, QUIETS, BAD_NOISY, DONE, HASH_EVASION, GEN_ALL, ALL_MOVES };
    Worker& w;
    const Position& pos;
    const Stack* ss;
    int policy_ply = -1;   // where to ask the move predictor, if at all
    float likely[256];     // its opinion of each quiet move
    float current = 0;     // and of the move last handed out
    float left = 1;        // probability of the quiet moves not handed out yet
    float habit_guess = 9; // expected result here, if habits are to be consulted
    Move hash, killer{};
    int stage = HASH, at = 0, threshold;
    bool noisy_only;
    MoveList list;
    int score[256];
    Move bad[128];
    int bad_size = 0, bad_at = 0;

    int noisy_score(Move m) const {
        PieceType victim = pos.captured(m);
        return SEE_VALUE[victim] * 16 + (m.is_promo() && m.promo() == QUEEN ? 14000 : 0) + w.noisy_hist[pos.moved(m)][m.to()][victim];
    }
    Move best_next() {
        int best = at;
        for (int i = at + 1; i < list.size; i++)
            if (score[i] > score[best]) best = i;
        std::swap(list.moves[at], list.moves[best]);
        std::swap(score[at], score[best]);
        if (policy_ply >= 0) std::swap(likely[at], likely[best]);
        return list.moves[at++];
    }

public:
    // Main search: everything. Captures losing more than a history-dependent margin come last.
    MovePicker(Worker& w_, const Position& p, const Stack* s, Move hash_, int depth, int ply)
        : w(w_), pos(p), ss(s), hash(hash_), threshold(0), noisy_only(false) {
        if (!pos.is_legal(hash)) hash = NULL_MOVE, stage = GEN_NOISY;
        killer = ss->killer;
        if (killer == hash || !pos.is_legal(killer) || pos.is_noisy(killer)) killer = NULL_MOVE;
        if (policy::available() && depth >= w.prm.policy_depth && !pos.in_check()) policy_ply = ply;
        if (depth >= w.prm.habit_depth && w.prm.habit_weight && ss->eval != NO_SCORE) habit_guess = as_result(ss->eval);
    }
    // Quiescence and probcut: only noisy moves winning at least `threshold`, or all moves when evading check.
    MovePicker(Worker& w_, const Position& p, const Stack* s, Move hash_, int threshold_, bool evading)
        : w(w_), pos(p), ss(s), hash(hash_), threshold(threshold_), noisy_only(!evading) {
        if (evading) stage = GEN_ALL;
        if (!pos.is_legal(hash) || (!evading && (!pos.is_noisy(hash) || !pos.see_ge(hash, threshold)))) hash = NULL_MOVE;
        if (hash) stage = evading ? HASH_EVASION : HASH;
        else if (!evading) stage = GEN_NOISY;
    }

    // How much likelier than chance the predictor thinks the last move is, in units of log probability.
    float opinion() const { return current; }
    // Probability that the best quiet move has not been handed out yet, or 1 if there is no telling.
    float remaining() const { return left; }

    Move next(bool skip_quiets) {
        current = 0;
        switch (stage) {
            case HASH:
                stage = GEN_NOISY;
                return hash;
            case GEN_NOISY:
                generate<NOISY>(pos, list);
                for (int i = 0; i < list.size; i++) score[i] = noisy_score(list.moves[i]);
                stage = GOOD_NOISY;
                [[fallthrough]];
            case GOOD_NOISY:
                while (at < list.size) {
                    Move m = best_next();
                    int s = score[at - 1];
                    if (m == hash) continue;
                    if (!pos.see_ge(m, noisy_only ? threshold : -s / w.prm.good_noisy_div)) {
                        if (!noisy_only) bad[bad_size++] = m;
                        continue;
                    }
                    return m;
                }
                if (noisy_only) { stage = DONE; return NULL_MOVE; }
                stage = KILLER;
                [[fallthrough]];
            case KILLER:
                stage = GEN_QUIET;
                if (killer && !skip_quiets) return killer;
                [[fallthrough]];
            case GEN_QUIET:
                if (!skip_quiets) {
                    list.size = at = 0;
                    generate<QUIET>(pos, list);
                    for (int i = 0; i < list.size; i++) {
                        Move m = list.moves[i];
                        score[i] = m.is_promo() ? -60000 : w.quiet_history(pos, ss, m);
                    }
                    if (habit_guess < 2) {
                        const Habits::Context c = w.context(pos, ss);
                        for (int i = 0; i < list.size; i++) {
                            Habits::Slots s;
                            Habits::slots(c, Habits::word(pos.moved(list.moves[i]), list.moves[i]), s);
                            score[i] += int((w.habits.worth(s, habit_guess, float(w.prm.habit_trust)) - habit_guess) * float(w.prm.habit_weight));
                        }
                    }
                    if (policy_ply >= 0) {
                        policy::score(pos, w.acc, policy_ply, w.cache, list, likely);
                        for (int i = 0; i < list.size; i++) {
                            likely[i] = std::clamp(likely[i], -CLAMP, CLAMP);
                            score[i] += int(likely[i] * float(w.prm.policy_order));
                        }
                    }
                }
                stage = QUIETS;
                [[fallthrough]];
            case QUIETS:
                while (!skip_quiets && at < list.size) {
                    Move m = best_next();
                    if (m == hash || m == killer) continue;
                    if (policy_ply >= 0) current = likely[at - 1], left -= std::exp(current) / float(list.size);
                    return m;
                }
                stage = BAD_NOISY;
                [[fallthrough]];
            case BAD_NOISY:
                if (bad_at < bad_size) return bad[bad_at++];
                stage = DONE;
                [[fallthrough]];
            case DONE:
                return NULL_MOVE;
            case HASH_EVASION:
                stage = GEN_ALL;
                return hash;
            case GEN_ALL:
                generate<ALL>(pos, list);
                for (int i = 0; i < list.size; i++) {
                    Move m = list.moves[i];
                    score[i] = pos.is_noisy(m) ? 1000000 + noisy_score(m) : w.quiet_history(pos, ss, m);
                }
                stage = ALL_MOVES;
                [[fallthrough]];
            case ALL_MOVES:
                while (at < list.size) {
                    Move m = best_next();
                    if (m == hash || (skip_quiets && !pos.is_noisy(m))) continue;
                    return m;
                }
                return NULL_MOVE;
        }
        return NULL_MOVE;
    }
};

Worker::Worker(Shared& s, int id_) : shared(s), id(id_) {
    build_reductions();
    clear();
}

void Worker::build_reductions() {
    for (int d = 1; d < 64; d++)
        for (int m = 1; m < 64; m++) {
            const double x = std::log(d) * std::log(m);
            reductions[0][d][m] = int(prm.lmr_quiet_base + prm.lmr_quiet_slope * x);
            reductions[1][d][m] = int(prm.lmr_noisy_base + prm.lmr_noisy_slope * x);
        }
}

int Worker::gain(int depth) const { return std::min(prm.gain_mul * depth - 90, prm.gain_max); }
int Worker::penalty(int depth) const { return -std::min(prm.loss_mul * depth - 60, prm.loss_max); }

void Worker::clear() {
    std::memset(main_hist, 0, sizeof main_hist);
    std::memset(noisy_hist, 0, sizeof noisy_hist);
    std::memset(pawn_hist, 0, sizeof pawn_hist);
    std::memset(cont_hist, 0, sizeof cont_hist);
    habits.clear();
    std::memset(cont_corr_hist, 0, sizeof cont_corr_hist);
    std::memset(pawn_corr, 0, sizeof pawn_corr);
    std::memset(latent_corr, 0, sizeof latent_corr);
    std::memset(piece_corr, 0, sizeof piece_corr);
}

int Worker::evaluate(const Position& pos, Stack* ss, int ply) {
    int v;
    ss->doubt = 0, ss->latent = -1;
    if (policy::available()) {
        alignas(64) float summary[nnue::SUMMARY];
        v = nnue::evaluate(pos, acc, ply, cache, summary);
        ss->doubt = std::clamp(policy::doubt(pos, summary) / DOUBT_STEP, 1, DOUBT_MAX);
        ss->latent = policy::signature(summary);
    } else {
        v = nnue::available() ? nnue::evaluate(pos, acc, ply, cache) : hand_eval(pos);
    }
    return std::clamp(v, -MATE_BOUND + 1, MATE_BOUND - 1);
}

int Worker::stretch(int margin, int doubt, int weight) const {
    if (!doubt) return margin;
    const int off = (doubt * DOUBT_STEP + DOUBT_STEP / 2 - prm.doubt_middle) * 1024 / prm.doubt_middle;
    return margin * std::max(128, 1024 + off * weight / 1024) / 1024;
}

// Shift the raw evaluation by how wrong it has been in similar positions, and fade it as the 50-move rule nears.
int Worker::correct(const Position& pos, const Stack* ss, int raw) const {
    Color us = pos.stm();
    int c = prm.corr_pawn * pawn_corr[us][pos.pawn_key & 16383] +
            prm.corr_piece * (piece_corr[us][WHITE][pos.non_pawn_key[WHITE] & 16383] + piece_corr[us][BLACK][pos.non_pawn_key[BLACK] & 16383]);
    if ((ss - 1)->move && (ss - 2)->cont_corr) {
        Move m = (ss - 1)->move;
        c += prm.corr_cont * (*(ss - 2)->cont_corr)[pos.board[m.to()]][m.to()];
    }
    if (ss->latent >= 0) c += prm.corr_latent * latent_corr[us][ss->latent];
    int v = raw * (220 - pos.rule50) / 220 + c / 1024;
    return std::clamp(v, -MATE_BOUND + 1, MATE_BOUND - 1);
}

void Worker::learn_correction(const Position& pos, const Stack* ss, int diff, int depth) {
    Color us = pos.stm();
    int bonus = std::clamp(diff * depth / 8, -CORR_MAX / 4, CORR_MAX / 4);
    nudge(pawn_corr[us][pos.pawn_key & 16383], bonus, CORR_MAX);
    if (ss->latent >= 0) nudge(latent_corr[us][ss->latent], bonus, CORR_MAX);
    nudge(piece_corr[us][WHITE][pos.non_pawn_key[WHITE] & 16383], bonus, CORR_MAX);
    nudge(piece_corr[us][BLACK][pos.non_pawn_key[BLACK] & 16383], bonus, CORR_MAX);
    if ((ss - 1)->move && (ss - 2)->cont_corr) {
        Move m = (ss - 1)->move;
        nudge((*(ss - 2)->cont_corr)[pos.board[m.to()]][m.to()], bonus, CORR_MAX);
    }
}

int Worker::quiet_history(const Position& pos, const Stack* ss, Move m) const {
    Piece pc = pos.moved(m);
    Square to = m.to();
    bool a = pos.threats & bb(m.from()), b = pos.threats & bb(to);
    int h = main_hist[pos.stm()][a][b][m.from_to()] + pawn_hist[pos.pawn_key & 511][pc][to];
    if ((ss - 1)->cont) h += (*(ss - 1)->cont)[pc][to];
    if ((ss - 2)->cont) h += (*(ss - 2)->cont)[pc][to];
    if ((ss - 4)->cont) h += (*(ss - 4)->cont)[pc][to] / 2;
    return h;
}

void Worker::update_quiet(const Position& pos, Stack* ss, Move m, int bonus) {
    Piece pc = pos.moved(m);
    Square to = m.to();
    bool a = pos.threats & bb(m.from()), b = pos.threats & bb(to);
    nudge(main_hist[pos.stm()][a][b][m.from_to()], bonus, HIST_MAX);
    nudge(pawn_hist[pos.pawn_key & 511][pc][to], bonus, HIST_MAX);
    for (int back : {1, 2, 4})
        if ((ss - back)->cont) nudge((*(ss - back)->cont)[pc][to], bonus, HIST_MAX);
}

void Worker::update_noisy(const Position& pos, Move m, int bonus) {
    nudge(noisy_hist[pos.moved(m)][m.to()][pos.captured(m)], bonus, HIST_MAX);
}

bool Worker::is_draw(const Position& pos, int ply) const {
    if (pos.insufficient_material()) return true;
    if (pos.rule50 >= 100) {
        if (!pos.in_check()) return true;
        MoveList list;
        generate<ALL>(pos, list);
        return list.size > 0;
    }
    const int here = int(root_key) + ply, reach = std::min({int(pos.rule50), int(pos.since_null), here});
    int seen = 0;
    for (int i = 4; i <= reach; i += 2)
        if (keys[here - i] == pos.key) {
            // Once is enough inside the search; before the root it must have happened twice.
            if (i < ply || ++seen == 2) return true;
        }
    return false;
}

void Worker::make(const Position& pos, Position& next, Stack* ss, Move m, int ply) {
    Piece pc = m ? pos.moved(m) : NO_PIECE;
    ss->move = m;
    ss->word = Habits::word(pc, m);
    ss->cont = &cont_hist[pc][m.to()];
    ss->cont_corr = &cont_corr_hist[pc][m.to()];
    if (!m) ss->cont = ss->cont_corr = nullptr;
    next = pos;
    nnue::Accumulator& a = acc[ply + 1];
    a.ready[WHITE] = a.ready[BLACK] = false;
    if (m) next.make(m, a.dirty);
    else next.make_null(), a.dirty = Dirty{};
    shared.tt.prefetch(next.key);
    keys[root_key + ply + 1] = next.key;
    nodes_.store(nodes_.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);
}

bool Worker::out_of_time() {
    if (aborted) return true;
    u64 n = nodes();
    if (id == 0) {
        if (shared.limits.nodes && n >= shared.limits.nodes) shared.stop = true;
        if ((n & 1023) == 0 && shared.hard_ms && shared.elapsed_ms() >= shared.hard_ms) shared.stop = true;
    }
    return aborted = shared.stop.load(std::memory_order_relaxed);
}

template <bool PV>
int Worker::quiesce(const Position& pos, Stack* ss, int alpha, int beta, int ply) {
    if (PV) pv_len[ply] = ply, seldepth = std::max(seldepth, ply);
    if (out_of_time()) return 0;
    if (is_draw(pos, ply)) return 0;
    const bool in_check = pos.in_check();
    if (ply >= MAX_PLY - 2) return in_check ? 0 : evaluate(pos, ss, ply);

    TTHit hit = shared.tt.probe(pos.key, ply);
    const bool was_pv = PV || hit.pv;
    if (!PV && hit.score != NO_SCORE && (hit.bound & (hit.score >= beta ? LOWER : UPPER))) return hit.score;

    int raw = NO_SCORE, best, futility = -INF;
    if (in_check) {
        best = mated_in(ply);
        ss->eval = NO_SCORE;
    } else {
        if (hit.found && hit.eval != NO_SCORE) raw = hit.eval, ss->doubt = hit.doubt, ss->latent = -1;
        else raw = evaluate(pos, ss, ply);
        best = ss->eval = correct(pos, ss, raw);
        if (hit.score != NO_SCORE && !is_mate_score(hit.score) && (hit.bound & (hit.score > best ? LOWER : UPPER))) best = hit.score;
        if (best >= beta) {
            if (!is_mate_score(best) && !is_mate_score(beta)) best = (best + beta) / 2;
            if (!hit.found) shared.tt.store(hit, pos.key, ply, NULL_MOVE, NO_SCORE, raw, ss->doubt, 0, NONE, was_pv);
            return best;
        }
        alpha = std::max(alpha, best);
        futility = ss->eval + stretch(prm.qs_futility, ss->doubt, prm.doubt_qs);
    }

    const int start_alpha = alpha;
    Move best_move{};
    MovePicker picker(*this, pos, ss, hit.move, -prm.qs_see, in_check);
    int tried = 0;
    bool skip_quiets = false;
    while (Move m = picker.next(skip_quiets)) {
        if (best > -MATE_BOUND) {
            if (in_check) {
                // One quiet evasion that does not get mated is enough.
                if (!pos.is_noisy(m)) skip_quiets = true;
            } else if (futility <= alpha && !pos.see_ge(m, 1)) {
                best = std::max(best, futility);
                continue;
            }
        }
        tried++;
        Position next;
        make(pos, next, ss, m, ply);
        int score = -quiesce<PV>(next, ss + 1, -beta, -alpha, ply + 1);
        if (aborted) return 0;
        if (score <= best) continue;
        best = score;
        if (score <= alpha) continue;
        best_move = m;
        if (PV) {
            pv[ply][ply] = m;
            std::copy(pv[ply + 1] + ply + 1, pv[ply + 1] + pv_len[ply + 1], pv[ply] + ply + 1);
            pv_len[ply] = std::max(pv_len[ply + 1], ply + 1);
        }
        if (score >= beta) break;
        alpha = score;
    }
    if (in_check && !tried && best <= -MATE_BOUND) return mated_in(ply);

    Bound bound = best >= beta ? LOWER : best > start_alpha && PV ? EXACT : UPPER;
    shared.tt.store(hit, pos.key, ply, best_move, best, raw, in_check ? 0 : ss->doubt, 0, bound, was_pv);
    return best;
}

template <bool PV>
int Worker::search(const Position& pos, Stack* ss, int alpha, int beta, int depth, int ply, bool cut) {
    if (depth <= 0) return quiesce<PV>(pos, ss, alpha, beta, ply);
    const bool root = ply == 0, in_check = pos.in_check();
    if (PV) pv_len[ply] = ply, seldepth = std::max(seldepth, ply);
    if (out_of_time()) return 0;

    if (!root) {
        if (is_draw(pos, ply)) return 1 - int(nodes() & 2);
        if (ply >= MAX_PLY - 2) return in_check ? 0 : evaluate(pos, ss, ply);
        alpha = std::max(alpha, mated_in(ply));
        beta = std::min(beta, -mated_in(ply + 1));
        if (alpha >= beta) return alpha;
    }

    const Move excluded = ss->excluded;
    TTHit hit = shared.tt.probe(pos.key, ply);
    if (root && root_best) hit.move = root_best;
    const bool was_pv = PV || hit.pv;

    if (!PV && !excluded && hit.depth >= depth && hit.score != NO_SCORE && pos.rule50 < 90 &&
        (hit.bound & (hit.score >= beta ? LOWER : UPPER))) {
        if (hit.score >= beta && hit.move && pos.is_legal(hit.move) && !pos.is_noisy(hit.move)) update_quiet(pos, ss, hit.move, gain(depth));
        return hit.score;
    }

    // Static evaluation. `guess` also uses the hash score.
    int raw = NO_SCORE, guess = NO_SCORE;
    if (in_check) {
        ss->eval = NO_SCORE;
    } else if (excluded) {
        raw = guess = ss->eval;
    } else {
        if (hit.found && hit.eval != NO_SCORE) raw = hit.eval, ss->doubt = hit.doubt, ss->latent = -1;
        else raw = evaluate(pos, ss, ply);
        guess = ss->eval = correct(pos, ss, raw);
        if (!hit.found) shared.tt.store(hit, pos.key, ply, NULL_MOVE, NO_SCORE, raw, ss->doubt, 0, NONE, was_pv);
        if (hit.score != NO_SCORE && !is_mate_score(hit.score) && (hit.bound & (hit.score > guess ? LOWER : UPPER))) guess = hit.score;
    }
    bool improving = false;
    if (!in_check) {
        if ((ss - 2)->eval != NO_SCORE) improving = ss->eval > (ss - 2)->eval;
        else if ((ss - 4)->eval != NO_SCORE) improving = ss->eval > (ss - 4)->eval;
        else improving = true;
    }
    const bool opponent_worsening = !in_check && (ss - 1)->eval != NO_SCORE && ss->eval > -(ss - 1)->eval + 2;

    (ss + 1)->killer = NULL_MOVE;
    (ss + 2)->cutoffs = 0;
    ss->double_ext = root ? 0 : (ss - 1)->double_ext;

    if (!PV && !in_check && !excluded) {
        // Far above beta: assume it holds.
        if (depth <= 9 && guess >= beta && !is_mate_score(beta) && !is_mate_score(guess) &&
            guess - stretch(prm.rfp_mul * depth, ss->doubt, prm.doubt_rfp) + prm.rfp_improving * improving + prm.rfp_worsening * opponent_worsening >= beta)
            return (guess + beta) / 2;

        // Far below alpha: only tactics could help.
        if (depth <= 4 && guess + prm.razor_base + prm.razor_mul * depth * depth < alpha) {
            int score = quiesce<false>(pos, ss, alpha, alpha + 1, ply);
            if (score <= alpha || aborted) return score;
        }

        // Give the opponent a free move. If that still fails high, so would a real move.
        if (depth >= 2 && cut && guess >= beta && ss->eval >= beta - prm.null_slope * depth + prm.null_margin && (ss - 1)->move && pos.has_non_pawns(pos.stm()) && beta > -MATE_BOUND) {
            int r = (prm.null_base + prm.null_depth * depth) / 1024 + std::min((guess - beta) / prm.null_eval, 4);
            Position next;
            make(pos, next, ss, NULL_MOVE, ply);
            int score = -search<false>(next, ss + 1, -beta, -beta + 1, depth - r, ply + 1, false);
            if (aborted) return 0;
            if (score >= beta) {
                if (depth < 15) return is_mate_score(score) ? beta : score;
                // Deep nodes: confirm with a normal search, to catch zugzwang.
                Move keep = (ss - 1)->move;
                (ss - 1)->move = NULL_MOVE;
                int check = search<false>(pos, ss, beta - 1, beta, depth - r, ply, false);
                (ss - 1)->move = keep;
                if (check >= beta) return is_mate_score(score) ? beta : score;
            }
        }

        // A capture that beats beta by a margin at low depth very likely beats beta at full depth.
        const int high = beta + prm.probcut_margin - prm.probcut_improving * improving;
        if (depth >= 5 && !is_mate_score(beta) && !(hit.score != NO_SCORE && hit.depth >= depth - 3 && hit.score < high)) {
            MovePicker picker(*this, pos, ss, hit.move, high - ss->eval, false);
            while (Move m = picker.next(false)) {
                Position next;
                make(pos, next, ss, m, ply);
                int score = -quiesce<false>(next, ss + 1, -high, -high + 1, ply + 1);
                if (score >= high) score = -search<false>(next, ss + 1, -high, -high + 1, depth - 4, ply + 1, !cut);
                if (aborted) return 0;
                if (score >= high) {
                    shared.tt.store(hit, pos.key, ply, m, score, raw, ss->doubt, depth - 3, LOWER, was_pv);
                    return is_mate_score(score) ? score : score - (high - beta);
                }
            }
        }
    }

    // No hash move here means this node was not expected to matter: search it more shallowly.
    if (depth >= 4 && (PV || cut) && !hit.move && !excluded) depth--;

    const int start_alpha = alpha;
    int best = -INF, tried = 0;
    Move best_move{};
    Move quiets[64], noisies[32];
    int quiet_count = 0, noisy_count = 0;
    bool skip_quiets = false;
    const bool hash_noisy = hit.move && pos.is_legal(hit.move) && pos.is_noisy(hit.move);

    MovePicker picker(*this, pos, ss, hit.move, depth, ply);
    while (Move m = picker.next(skip_quiets)) {
        if (m == excluded) continue;
        tried++;
        const bool noisy = pos.is_noisy(m);
        const int history = noisy ? noisy_hist[pos.moved(m)][m.to()][pos.captured(m)] : quiet_history(pos, ss, m);
        int base_r = reductions[noisy][std::min(depth, 63)][std::min(tried, 63)];
        if (const float o = picker.opinion(); o != 0) base_r -= int((o + float(prm.policy_centre) / 1000) * float(prm.policy_reduce));

        if (!root && best > -MATE_BOUND && pos.has_non_pawns(pos.stm())) {
            const int reduced = std::max(0, depth - base_r / 1024 + history / prm.prune_hist_div);
            if (!noisy) {
                if (tried * 1024 > (prm.lmp_base + prm.lmp_mul * depth * depth) / (2 - improving)) skip_quiets = true;
                if (!PV && picker.remaining() * float(1000 * depth * depth) < float(prm.policy_tail)) skip_quiets = true;
                if (!in_check && reduced <= 9 && ss->eval + stretch(prm.futility_base + prm.futility_mul * reduced, ss->doubt, prm.doubt_futility) <= alpha) skip_quiets = true;
                if (depth <= 5 && history < -prm.hist_prune * depth) continue;
                if (!pos.see_ge(m, -prm.see_quiet * reduced * reduced)) continue;
            } else if (depth <= 9 && !pos.see_ge(m, -prm.see_noisy * depth - history / prm.see_hist)) {
                continue;
            }
        }

        // If the hash move is much better than every alternative, look deeper at it.
        int extension = 0;
        if (!root && !excluded && m == hit.move && depth >= 6 + was_pv && hit.depth >= depth - 3 && (hit.bound & LOWER) && !is_mate_score(hit.score) && ply < 2 * root_depth) {
            const int bar = hit.score - depth * prm.singular_margin * (3 + 2 * (was_pv && !PV)) / 3072;
            ss->excluded = m;
            int score = search<false>(pos, ss, bar - 1, bar, (depth - 1) / 2, ply, cut);
            ss->excluded = NULL_MOVE;
            if (aborted) return 0;
            if (score < bar) {
                extension = 1;
                if (!PV && score < bar - prm.double_margin && ss->double_ext <= 8) extension = 2 + (!noisy && score < bar - prm.triple_margin);
            } else if (bar >= beta) {
                return bar;  // several moves beat beta
            } else if (hit.score >= beta) {
                extension = -2 - !PV;
            } else if (cut) {
                extension = -2;
            }
        }

        const u64 before = nodes();
        Position next;
        ss->history = history;
        ss->double_ext = (root ? 0 : (ss - 1)->double_ext) + (extension >= 2);
        make(pos, next, ss, m, ply);
        const int full = depth - 1 + extension;
        int score = -INF;

        if (depth >= 2 && tried > 1 + root) {
            int r = base_r;
            r -= was_pv * prm.lmr_was_pv + PV * prm.lmr_pv;
            r += cut * prm.lmr_cut;
            r += !improving * prm.lmr_worsening;
            r += (hash_noisy && !noisy) * prm.lmr_hash_noisy;
            r += ((ss + 1)->cutoffs > 2) * prm.lmr_cutoffs;
            r -= next.in_check() * prm.lmr_check;
            if (!in_check && ss->doubt) r -= stretch(1024, ss->doubt, prm.doubt_lmr) - 1024;
            r -= history * 1024 / (noisy ? prm.lmr_hist_noisy : prm.lmr_hist_quiet);
            const int d = std::clamp(full - r / 1024, 1, std::max(1, full + PV));
            score = -search<false>(next, ss + 1, -alpha - 1, -alpha, d, ply + 1, true);
            if (score > alpha && d < full) {
                int deeper = full + (score > best + prm.deeper_margin + 2 * full) - (score < best + full);
                if (deeper > d) score = -search<false>(next, ss + 1, -alpha - 1, -alpha, deeper, ply + 1, !cut);
                if (!noisy) {
                    int bonus = score <= alpha ? penalty(depth) : gain(depth);
                    for (int back : {1, 2, 4})
                        if ((ss - back)->cont) nudge((*(ss - back)->cont)[pos.moved(m)][m.to()], bonus, HIST_MAX);
                }
            }
        } else if (!PV || tried > 1) {
            score = -search<false>(next, ss + 1, -alpha - 1, -alpha, full, ply + 1, !cut);
        }
        if (PV && (tried == 1 || score > alpha)) score = -search<true>(next, ss + 1, -beta, -alpha, full, ply + 1, false);
        if (aborted) return 0;
        if (root) root_nodes[m.from_to()] += nodes() - before;

        if (score > best) {
            best = score;
            if (score > alpha) {
                best_move = m;
                if (root) root_best = m, root_score = score;
                if (PV) {
                    pv[ply][ply] = m;
                    std::copy(pv[ply + 1] + ply + 1, pv[ply + 1] + pv_len[ply + 1], pv[ply] + ply + 1);
                    pv_len[ply] = std::max(pv_len[ply + 1], ply + 1);
                }
                if (score >= beta) {
                    ss->cutoffs++;
                    break;
                }
                alpha = score;
            }
        }
        if (m != best_move) {
            if (noisy && noisy_count < 32) noisies[noisy_count++] = m;
            if (!noisy && quiet_count < 64) quiets[quiet_count++] = m;
        }
    }

    if (!tried) return excluded ? alpha : in_check ? mated_in(ply) : 0;
    if (best == -INF) best = alpha;  // only possible if every move was the excluded one

    if (best >= beta) {
        const int up = gain(depth + (best > beta + 60)), down = penalty(depth);
        if (!pos.is_noisy(best_move)) {
            ss->killer = best_move;
            update_quiet(pos, ss, best_move, up);
            for (int i = 0; i < quiet_count; i++) update_quiet(pos, ss, quiets[i], down);
        } else {
            update_noisy(pos, best_move, up);
        }
        for (int i = 0; i < noisy_count; i++) update_noisy(pos, noisies[i], down);
        if (!is_mate_score(best) && !is_mate_score(beta) && !is_mate_score(alpha)) best = (best * depth + beta) / (depth + 1);
    } else if (best <= start_alpha && !root && (ss - 1)->move && !excluded) {
        // The opponent's last move refuted everything here.
        Move prev = (ss - 1)->move;
        if ((ss - 2)->cont && !prev.is_promo()) nudge((*(ss - 2)->cont)[pos.board[prev.to()]][prev.to()], gain(depth) / 2, HIST_MAX);
    }

    // The search teaches habits too: what refuted the last move, and what did not.
    if (prm.habit_learn && prm.habit_weight && !excluded && depth >= 3 && !in_check) {
        const Habits::Context c = context(pos, ss);
        const float r = as_result(best), weight = std::min(float(depth) / 4, 3.0f);
        auto teach = [&](Move m, float w) {
            Habits::Slots s;
            Habits::slots(c, Habits::word(pos.moved(m), m), s);
            habits.learn(s, r, w);
        };
        if (best_move && !pos.is_noisy(best_move)) teach(best_move, weight);
        // The others are only known to be no better than this.
        for (int i = 0; i < std::min(quiet_count, 8); i++) if (r < as_result(ss->eval)) teach(quiets[i], weight / 2);
    }

    if (!excluded) {
        const Bound bound = best >= beta ? LOWER : best > start_alpha && PV ? EXACT : UPPER;
        shared.tt.store(hit, pos.key, ply, best_move, best, raw, in_check ? 0 : ss->doubt, depth, bound, was_pv);
        if (!in_check && (!best_move || !pos.is_noisy(best_move)) && !is_mate_score(best) && !(bound == LOWER && best <= ss->eval) && !(bound == UPPER && best >= ss->eval))
            learn_correction(pos, ss, best - ss->eval, depth);
    }
    return best;
}

// Plays one imaginary game from the root and learns from it. Moves are drawn by how good they look: the move predictor
// and the history tables give a first impression, habits from earlier dreams correct it. The network, after a search of
// captures, judges where the dream ends.
void Worker::dream(const Position& root, Stack* ss, int length) {
    Position at = root;
    Habits::Slots used[64];
    int n = 0;
    float result = 0;
    bool ended = false;
    MoveList list;
    float opinion[256], likely[256];
    length = std::min(length, 40);
    for (; n < length; n++) {
        list.size = 0;
        generate<ALL>(at, list);
        if (!list.size) { result = at.in_check() ? -1.0f : 0.0f, ended = true; break; }
        if (n && is_draw(at, n)) { ended = true; break; }
        (ss + n)->eval = at.in_check() ? NO_SCORE : correct(at, ss + n, evaluate(at, ss + n, n));
        const float now = at.in_check() ? result : as_result((ss + n)->eval);
        MoveList quiet;
        for (Move m : list) if (!at.is_noisy(m)) quiet.add(m);
        std::fill(likely, likely + quiet.size, 0.0f);
        if (policy::available() && !at.in_check()) policy::score(at, acc, n, cache, quiet, likely);
        for (int i = 0, k = 0; i < list.size; i++) {
            const Move m = list.moves[i];
            if (!at.is_noisy(m)) opinion[i] = 0.06f * std::clamp(likely[k++], -4.0f, 3.0f) - 0.12f + float(quiet_history(at, ss + n, m)) / 600000;
            else opinion[i] = at.see_ge(m, 1) ? 0.12f : at.see_ge(m, 0) ? 0.0f : -0.35f;
        }
        const Habits::Context c = context(at, ss + n);
        int pick = 0;
        float top = -1e9f;
        for (int i = 0; i < list.size; i++) {
            Habits::Slots s;
            Habits::slots(c, Habits::word(at.moved(list.moves[i]), list.moves[i]), s);
            const float noise = -std::log(-std::log((float(dream_rng.next() >> 40) + 0.5f) / float(1 << 24)));
            const float v = habits.worth(s, now + opinion[i], float(prm.habit_trust)) + float(prm.dream_heat) / 1000 * noise;
            if (v > top) top = v, pick = i;
        }
        Habits::slots(c, Habits::word(at.moved(list.moves[pick]), list.moves[pick]), used[n]);
        Position next;
        make(at, next, ss + n, list.moves[pick], n);
        at = next;
        result = -now;  // in case the next position is a check, where the network is not asked
    }
    if (!ended) result = as_result(quiesce<true>(at, ss + n, -INF, INF, n));
    if (aborted) return;
    for (int i = n; i-- > 0;) {
        result = -result;
        habits.learn(used[i], result);
    }
}

void Worker::print_info(int depth, int score, const std::vector<std::unique_ptr<Worker>>* team, const char* bound) {
    u64 n = nodes();
    if (team) {
        n = 0;
        for (auto& w : *team) n += w->nodes();
    }
    i64 ms = shared.elapsed_ms();
    printf("info depth %d seldepth %d score ", depth, seldepth + 1);
    if (is_mate_score(score)) printf("mate %d", score > 0 ? (MATE - score + 1) / 2 : -(MATE + score) / 2);
    else printf("cp %d", score);
    printf("%s nodes %llu nps %llu hashfull %d time %lld pv", bound, (unsigned long long)n, (unsigned long long)(n * 1000 / std::max<i64>(ms, 1)), shared.tt.permill_full(), (long long)ms);
    if (pv_len[0] == 0) printf(" %s", move_name(root_best).c_str());
    for (int i = 0; i < pv_len[0]; i++) printf(" %s", move_name(pv[0][i]).c_str());
    puts("");
    fflush(stdout);
}

SearchResult Worker::think(const Position& root, const std::vector<u64>& game, const std::vector<std::unique_ptr<Worker>>* team) {
    keys = game;
    root_key = keys.size() - 1;
    keys.resize(keys.size() + MAX_PLY + 2);
    nodes_ = 0;
    aborted = false;
    root_best = NULL_MOVE;
    std::memset(root_nodes, 0, sizeof root_nodes);
    acc[0].ready[WHITE] = acc[0].ready[BLACK] = false;
    acc[0].dirty = Dirty{};
    cache.clear();  // the network may have been changed since the last search

    SearchResult result;
    MoveList legal;
    generate<ALL>(root, legal);
    if (!legal.size) return result;
    result.best = legal.moves[0];

    Stack stack[MAX_PLY + 12];
    Stack* ss = stack + 6;
    Move reported{};
    int stable = 0, average = NO_SCORE;
    double calm = 1.0;

    // Dream first, up to a share of the budget, then search with what was learned.
    if (prm.dream_share && prm.habit_weight && shared.limits.depth > 20 && legal.size > 1) {
        const u64 node_share = std::max(shared.limits.nodes, shared.limits.soft_nodes) * u64(prm.dream_share) / 1000;
        const i64 time_share = shared.soft_ms < (1 << 30) ? shared.soft_ms * prm.dream_share / 1000 : shared.hard_ms * prm.dream_share / 1000;
        while (!aborted && (node_share ? nodes() < node_share : time_share && shared.elapsed_ms() < time_share)) dream(root, ss, prm.dream_length);
        for (int i = -6; i < MAX_PLY + 5; i++) stack[i + 6] = Stack{};
    }

    for (int depth = 1; depth <= std::min(shared.limits.depth, MAX_PLY - 10); depth++) {
        seldepth = 0;
        root_depth = depth;
        int window = prm.aspiration, score = 0, reduce = 0;
        int alpha = -INF, beta = INF;
        if (depth >= 4) {
            window += std::min(std::abs(result.score) / 60, 40);
            alpha = std::max(-INF, result.score - window), beta = std::min(INF, result.score + window);
        }
        while (true) {
            score = search<true>(root, ss, alpha, beta, std::max(1, depth - reduce), 0, false);
            if (aborted) break;
            const char* bound = score <= alpha ? " upperbound" : " lowerbound";
            if (score <= alpha) {
                beta = (alpha + beta) / 2;
                alpha = std::max(-INF, score - window);
                reduce = 0;
            } else if (score >= beta) {
                beta = std::min(INF, score + window);
                reduce = std::min(reduce + 1, 3);
            } else {
                break;
            }
            if (id == 0 && !quiet && shared.elapsed_ms() > 3000) print_info(depth, score, team, bound);
            window += window / 2;
            if (window > 900) alpha = -INF, beta = INF;
        }
        if (root_best) {
            stable = root_best == result.best ? stable + 1 : 0;
            result.best = root_best;
        }
        if (aborted) {
            // The unfinished iteration found a better move: report it before answering.
            if (id == 0 && !quiet && result.depth && result.best != reported)
                print_info(depth, root_score, team, "");
            break;
        }

        int drop = result.depth ? result.score - score : 0;
        result.score = score;
        result.depth = depth;
        average = average == NO_SCORE ? score : (average * 3 + score) / 4;
        if (id != 0) continue;
        if (!quiet) print_info(depth, score, team, "");
        reported = result.best;

        const u64 n = nodes();
        if (shared.limits.soft_nodes && n >= shared.limits.soft_nodes) break;
        if (shared.soft_ms) {
            double focus = double(root_nodes[result.best.from_to()]) / std::max<u64>(n, 1);
            calm = 1.30 - 0.08 * std::min(stable, 7);
            double worry = std::clamp(1.0 + (drop + average - score) * 0.006, 0.8, 1.5);
            double scale = depth >= 6 ? calm * worry * (2.1 - 1.45 * focus) : 1.0;
            if (shared.elapsed_ms() >= shared.soft_ms * scale) break;
            if (legal.size == 1 && !shared.limits.movetime && depth >= 8) break;
        }
    }
    return result;
}
