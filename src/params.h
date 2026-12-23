// Numbers the search depends on. A normal build fixes them at compile time;
// building with -DARBOR_TUNE gives every worker its own copy, so that tools/tune.cpp can play them off.
#pragma once

//   name, default, smallest, largest
#define ARBOR_PARAMS(X)            \
    X(lmr_quiet_base, 870, 200, 1800)     /* reductions, in 1/1024 ply */ \
    X(lmr_quiet_slope, 488, 250, 800)     \
    X(lmr_noisy_base, 102, -500, 900)     \
    X(lmr_noisy_slope, 320, 120, 600)     \
    X(lmr_was_pv, 1000, 0, 2500)          \
    X(lmr_pv, 700, 0, 2000)               \
    X(lmr_cut, 1900, 500, 3500)           \
    X(lmr_worsening, 600, 0, 1800)        \
    X(lmr_hash_noisy, 800, 0, 2000)       \
    X(lmr_cutoffs, 800, 0, 2000)          \
    X(lmr_check, 900, 0, 2000)            \
    X(lmr_hist_quiet, 13000, 5000, 28000) \
    X(lmr_hist_noisy, 9000, 4000, 24000)  \
    X(deeper_margin, 45, 5, 120)          \
    X(gain_mul, 170, 60, 350)             \
    X(gain_max, 1900, 800, 4000)          \
    X(loss_mul, 190, 60, 400)             \
    X(loss_max, 1700, 600, 4000)          \
    X(rfp_mul, 78, 35, 140)               \
    X(rfp_improving, 65, 0, 140)          \
    X(rfp_worsening, 20, 0, 80)           \
    X(razor_base, 220, 60, 500)           \
    X(razor_mul, 115, 30, 300)            \
    X(null_margin, 130, 0, 300)           \
    X(null_slope, 18, 0, 45)              \
    X(null_base, 4096, 2500, 6500)        /* in 1/1024 ply */ \
    X(null_depth, 341, 100, 600)          \
    X(null_eval, 190, 80, 400)            \
    X(probcut_margin, 190, 80, 350)       \
    X(probcut_improving, 50, 0, 120)      \
    X(lmp_base, 4096, 1000, 10000)        \
    X(lmp_mul, 1024, 400, 2200)           \
    X(futility_base, 110, 20, 260)        \
    X(futility_mul, 95, 40, 180)          \
    X(hist_prune, 4200, 1500, 9000)       \
    X(prune_hist_div, 11000, 5000, 25000) \
    X(see_quiet, 24, 8, 60)               \
    X(see_noisy, 95, 40, 180)             \
    X(see_hist, 40, 15, 120)              \
    X(singular_margin, 1536, 500, 3500)   /* in 1/1024 centipawn per ply */ \
    X(double_margin, 18, 0, 60)           \
    X(triple_margin, 90, 30, 200)         \
    X(good_noisy_div, 40, 15, 120)        \
    X(qs_futility, 140, 50, 300)          \
    X(qs_see, 20, -40, 120)               \
    X(aspiration, 14, 5, 40)              \
    X(corr_pawn, 64, 0, 160)              /* correction weights, in 1/1024 */ \
    X(corr_piece, 64, 0, 160)             \
    X(corr_cont, 64, 0, 160)              \
    X(dream_share, 100, 0, 900)           /* part of the budget spent dreaming, in 1/1000 */ \
    X(dream_length, 10, 2, 40)            /* plies in a dream */ \
    X(dream_heat, 60, 5, 400)             /* how adventurous dreams are, in 1/1000 of a full win */ \
    X(habit_depth, 4, 1, 12)              /* consult habits in the search from this depth on */ \
    X(habit_weight, 24000, 0, 100000)     /* what a habit worth a full win adds to a move's order */ \
    X(habit_trust, 6, 1, 60)              /* sightings before a habit counts as much as what it backs off to */ \
    X(habit_learn, 1, 0, 1)               /* 1: the search itself also teaches habits */ \
    X(corr_latent, 64, 0, 160)            /* likewise, for positions the network sees as alike */ \
    X(policy_tail, 1500, 0, 8000)         /* skip quiet moves once this / 1000 / depth^2 of the probability is left */ \
    X(doubt_middle, 130, 60, 220)         /* centipawns of doubt that leave the margins as they are */ \
    X(doubt_rfp, 400, 0, 1024)            /* how much doubt stretches each margin, in 1/1024 */ \
    X(doubt_futility, 400, 0, 1024)       \
    X(doubt_qs, 400, 0, 1024)             \
    X(doubt_lmr, 200, 0, 1000)            /* depth kept when in doubt, in 1/1024 ply */ \
    X(policy_depth, 4, 1, 8)              /* where the move predictor is worth its time */ \
    X(policy_order, 7000, 0, 16000)       /* weight in move ordering, per unit of log probability */ \
    X(policy_reduce, 450, 0, 900)         /* depth given or taken, in 1/1024 ply per unit */ \
    X(policy_centre, 700, -1500, 2500)    /* log probability, in 1/1000, that changes nothing */

struct SearchParams {
#define X(name, value, low, high) int name = value;
    ARBOR_PARAMS(X)
#undef X
};
