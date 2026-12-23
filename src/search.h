// Alpha-beta search.
#pragma once
#include <atomic>
#include <chrono>
#include <memory>
#include <vector>

#include "certainty.h"
#include "nnue.h"
#include "params.h"
#include "policy.h"
#include "position.h"
#include "tt.h"

struct Limits {
    i64 time[2] = {0, 0}, inc[2] = {0, 0}, movetime = 0;
    int movestogo = 0, depth = MAX_PLY - 10;
    u64 nodes = 0;       // stop at once after this many
    u64 soft_nodes = 0;  // start no new iteration after this many
    bool infinite = false;
};

// State shared by the threads of one search.
struct Shared {
    TT tt;
    std::atomic<bool> stop{false};
    Limits limits;
    std::chrono::steady_clock::time_point start;
    i64 soft_ms = 0, hard_ms = 0;  // 0: no clock
    explicit Shared(size_t mb = 16) : tt(mb) {}
    i64 elapsed_ms() const {
        return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count();
    }
    void begin(const Limits& l, Color stm, int overhead_ms);
};

using PieceTo = i16[12][64];

struct Stack {
    Move move{}, excluded{}, killer{};
    PieceTo* cont = nullptr;  // continuation history of the move made here
    PieceTo* cont_corr = nullptr;
    int eval = NO_SCORE;
    int doubt = 0;  // in steps of DOUBT_STEP; 0 when unknown
    int latent = -1;  // which group the network's middle layer puts this position in, or -1
    alignas(64) float summary[nnue::SUMMARY];  // the network's last layers, valid when latent >= 0
    int history = 0, reduction = 0, cutoffs = 0, double_ext = 0;
};

struct SearchResult {
    Move best{};
    int score = 0, depth = 0;
};

class Worker {
public:
    Worker(Shared& shared, int id);
    void clear();
    // `keys` are the hash keys of the game so far, ending with the key of `root`.
    SearchResult think(const Position& root, const std::vector<u64>& keys, const std::vector<std::unique_ptr<Worker>>* team = nullptr);
    u64 nodes() const { return nodes_.load(std::memory_order_relaxed); }
    bool quiet = false;  // print nothing
#ifdef ARBOR_TUNE
    SearchParams prm;
    void set_params(const SearchParams& p) { prm = p, build_reductions(); }
#else
    static constexpr SearchParams prm{};
#endif

private:
    friend class MovePicker;
    template <bool PV> int search(const Position& pos, Stack* ss, int alpha, int beta, int depth, int ply, bool cut);
    certainty::Question question(const Position& pos, const Stack* ss, int beta, int depth, int guess, bool improving, bool worsening, bool cut, const TTHit& hit) const;
    template <bool PV> int quiesce(const Position& pos, Stack* ss, int alpha, int beta, int ply);
    int evaluate(const Position& pos, Stack* ss, int ply);
    int stretch(int margin, int doubt, int weight) const;  // widen or narrow a margin by how sure the evaluation is
    void build_reductions();
    int gain(int depth) const;     // history bonus for a move that worked
    int penalty(int depth) const;  // and for one that did not
    int correct(const Position& pos, const Stack* ss, int raw) const;
    void learn_correction(const Position& pos, const Stack* ss, int diff, int depth);
    int quiet_history(const Position& pos, const Stack* ss, Move m) const;
    void update_quiet(const Position& pos, Stack* ss, Move m, int bonus);
    void update_noisy(const Position& pos, Move m, int bonus);
    bool is_draw(const Position& pos, int ply) const;
    void make(const Position& pos, Position& next, Stack* ss, Move m, int ply);
    bool out_of_time();
    void print_info(int depth, int score, const std::vector<std::unique_ptr<Worker>>* team, const char* bound);

    Shared& shared;
    int reductions[2][64][64];  // in 1/1024 ply, indexed by noisy, depth, move number
    const int id;
    std::atomic<u64> nodes_{0};
    int seldepth = 0, root_depth = 0;
    bool aborted = false;
    Move root_best{};
    int root_score = 0;
    u64 root_nodes[4096];
    std::vector<u64> keys;
    size_t root_key = 0;

    Move pv[MAX_PLY + 1][MAX_PLY + 1];
    int pv_len[MAX_PLY + 1];
    nnue::Accumulator acc[MAX_PLY + 1];
    nnue::Cache cache;

#ifdef ARBOR_COLLECT
    Rng record_rng{0x5EED};
#endif
    i16 main_hist[2][2][2][4096];
    i16 noisy_hist[12][64][7];
    i16 pawn_hist[512][12][64];
    i16 cont_hist[13][64][12][64];
    i16 cont_corr_hist[13][64][12][64];
    i16 pawn_corr[2][16384];
    i16 latent_corr[2][16384];
    i16 piece_corr[2][2][16384];
};
