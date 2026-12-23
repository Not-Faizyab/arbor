// Turns public training data in the "binpack" format into Arbor's own samples, spread at random over shards.
//
// usage: curl ... | convert out=data/ext shards=16 keep=0.25 [threads=4] [seed=1] [limit=N]
//
// Written from the format description at
// https://github.com/official-stockfish/Stockfish/blob/tools/docs/binpack.md
// Every move read is checked for legality, so a decoding mistake cannot go unnoticed.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <queue>
#include <string>
#include <thread>
#include <vector>

#include "../src/datagen.h"
#include "../src/position.h"

namespace {

using Bytes = std::vector<unsigned char>;

int signed_of(u16 r) {
    r = u16((r << 15) | (r >> 1));
    if (r & 0x8000) r ^= 0x7FFF;
    return i16(r);
}
int bits_for(int choices) { return choices <= 1 ? 0 : 32 - __builtin_clz(unsigned(choices - 1)); }
Square nth_square(u64 b, int n) {
    while (n--) b &= b - 1;
    return b ? lsb(b) : NO_SQ;
}

struct BitReader {
    const unsigned char *data, *end;
    size_t at = 0;  // in bits, most significant first
    int take(int n) {
        int v = 0;
        for (; n; n--, at++) {
            const unsigned char* p = data + at / 8;
            v = (v << 1) | (p < end ? (*p >> (7 - at % 8)) & 1 : 0);
        }
        return v;
    }
    int variable() {
        int v = 0;
        for (int shift = 0; shift < 20; shift += 4) {
            int block = take(5);
            v |= (block & 15) << shift;
            if (!(block & 16)) break;
        }
        return v;
    }
    size_t bytes() const { return (at + 7) / 8; }
};

// The format only keeps the en passant square when some capture there is legal.
void drop_useless_ep(Position& p) {
    if (p.ep == NO_SQ) return;
    MoveList list;
    generate<NOISY>(p, list);
    for (Move m : list) if (m.kind() == Move::EP) return;
    p.ep = NO_SQ;
}

bool read_stem_position(const unsigned char* b, Position& out) {
    static const char LETTER[] = "PpNnBbRrQqKk";
    u64 occ = 0;
    for (int i = 0; i < 8; i++) occ = (occ << 8) | b[i];
    if (popcount(occ) > 32) return false;
    char board[64] = {};
    std::string rights, ep = "-";
    char side = 'w';
    int i = 0;
    for (u64 o = occ; o; i++) {
        Square s = pop_lsb(o);
        int code = (b[8 + i / 2] >> (4 * (i & 1))) & 15;
        if (code == 12) {
            bool white = rank_of(s) == 3;
            board[s] = white ? 'P' : 'p';
            ep = square_name(white ? s - 8 : s + 8);
        } else if (code == 13) board[s] = 'R', rights += s == 0 ? 'Q' : 'K';
        else if (code == 14) board[s] = 'r', rights += s == 56 ? 'q' : 'k';
        else if (code == 15) board[s] = 'k', side = 'b';
        else board[s] = LETTER[code];
    }
    std::string fen;
    for (int r = 7; r >= 0; r--) {
        int gap = 0;
        for (int f = 0; f < 8; f++) {
            char c = board[make_square(f, r)];
            if (!c) { gap++; continue; }
            if (gap) fen += char('0' + gap), gap = 0;
            fen += c;
        }
        if (gap) fen += char('0' + gap);
        if (r) fen += '/';
    }
    auto p = Position::from_fen(fen + ' ' + side + ' ' + (rights.empty() ? "-" : rights) + ' ' + ep + " 0 1");
    if (!p) return false;
    out = *p;
    return true;
}

Move read_stem_move(int v) {
    Square from = (v >> 8) & 63, to = (v >> 2) & 63;
    switch (v >> 14) {
        case 1: return Move(from, to, Move::PROMO, PieceType((v & 3) + KNIGHT));
        case 2: return Move(from, from < to ? from + 2 : from - 2, Move::CASTLE);  // stored as king takes rook
        case 3: return Move(from, to, Move::EP);
        default: return Move(from, to);
    }
}

Move read_move(BitReader& in, const Position& p) {
    const Color us = p.stm();
    const u64 ours = p.colors[us], theirs = p.colors[~us], all = ours | theirs;
    const Square from = nth_square(ours, in.take(bits_for(popcount(ours))));
    if (from == NO_SQ) return NULL_MOVE;
    const PieceType t = type_of(p.board[from]);
    if (t == PAWN) {
        const int up = us == WHITE ? 8 : -8;
        u64 to = PAWN_ATT[us][from] & (theirs | (p.ep != NO_SQ ? bb(p.ep) : 0));
        if (!(all & bb(from + up))) {
            to |= bb(from + up);
            if (rank_of(relative(us, from)) == 1 && !(all & bb(from + 2 * up))) to |= bb(from + 2 * up);
        }
        if (rank_of(relative(us, from)) == 6) {
            int id = in.take(bits_for(popcount(to) * 4));
            Square s = nth_square(to, id / 4);
            return s == NO_SQ ? NULL_MOVE : Move(from, s, Move::PROMO, PieceType(id % 4 + KNIGHT));
        }
        Square s = nth_square(to, in.take(bits_for(popcount(to))));
        return s == NO_SQ ? NULL_MOVE : s == p.ep ? Move(from, s, Move::EP) : Move(from, s);
    }
    if (t == KING) {
        const u64 to = KING_ATT[from] & ~ours;
        const u8 long_right = us == WHITE ? WQ : BQ, short_right = us == WHITE ? WK : BK;
        const int plain = popcount(to), castlings = bool(p.castling & long_right) + bool(p.castling & short_right);
        const int id = in.take(bits_for(plain + castlings));
        if (id < plain) return Move(from, nth_square(to, id));
        return Move(from, id == plain && (p.castling & long_right) ? from - 2 : from + 2, Move::CASTLE);
    }
    const u64 to = piece_attacks(t, from, all) & ~ours;
    Square s = nth_square(to, in.take(bits_for(popcount(to))));
    return s == NO_SQ ? NULL_MOVE : Move(from, s);
}

struct Stats { std::atomic<u64> seen{0}, kept{0}, chains{0}, broken{0}, unscored{0}, noisy{0}, checks{0}, results[3] = {}; };

struct Shards {
    std::vector<FILE*> files;
    std::vector<std::unique_ptr<std::mutex>> locks;
};

void decode_chunk(const Bytes& chunk, Rng& rng, double keep, Shards& shards, std::vector<std::vector<Sample>>& buffers, Stats& st) {
    const unsigned char *p = chunk.data(), *end = p + chunk.size();
    const u64 keep_below = keep >= 1 ? ~0ull : u64(keep * 18446744073709551615.0);
    u64 seen = 0, kept = 0, unscored = 0, noisy = 0, checks = 0;
    while (p + 34 <= end) {
        st.chains++;
        Position pos;
        const bool ok = read_stem_position(p, pos);
        Move m = read_stem_move((p[24] << 8) | p[25]);
        int score = signed_of(u16((p[26] << 8) | p[27]));
        const int packed = (p[28] << 8) | p[29];
        int ply = packed & 0x3FFF, result = signed_of(u16(packed >> 14));
        const int count = (p[32] << 8) | p[33];
        p += 34;
        if (!ok) { st.broken++; return; }  // the length of the move list is only known by reading it
        BitReader in{p, end};
        int last = -score;
        for (int i = 0;; i++) {
            if (!pos.is_legal(m)) { st.broken++; return; }
            seen++;
            if (std::abs(score) > 20000) unscored++;  // marks positions its makers judged unfit for training
            else if (pos.in_check()) checks++;
            else if (pos.is_noisy(m)) noisy++;
            else if (ply >= 12 && rng.next() <= keep_below) {
                Sample s{};
                s.occ = pos.occ();
                int n = 0;
                for (u64 b = s.occ; b; n++) s.pieces[n / 2] |= u8(pos.board[pop_lsb(b)] << (4 * (n & 1)));
                s.score = i16(score);
                s.stm = u8(pos.stm());
                s.move = m.v;
                s.result = u8(result + 1);
                st.results[s.result]++;
                size_t to = size_t(rng.below(int(buffers.size())));
                buffers[to].push_back(s);
                kept++;
                if (buffers[to].size() >= 8192) {
                    std::lock_guard guard(*shards.locks[to]);
                    fwrite(buffers[to].data(), sizeof(Sample), buffers[to].size(), shards.files[to]);
                    buffers[to].clear();
                }
            }
            if (i == count) break;
            pos.make(m);
            drop_useless_ep(pos);
            m = read_move(in, pos);
            score = i16(last + signed_of(u16(in.variable())));
            last = -score;
            ply++;
            result = -result;
        }
        p += in.bytes();
    }
    st.seen += seen, st.kept += kept, st.unscored += unscored, st.noisy += noisy, st.checks += checks;
}

}  // namespace

int main(int argc, char** argv) {
    std::map<std::string, std::string> args = {{"out", ""}, {"shards", "16"}, {"keep", "1"}, {"threads", "4"}, {"seed", "1"}, {"limit", "0"}};
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        size_t eq = a.find('=');
        if (eq == std::string::npos || !args.count(a.substr(0, eq))) return fprintf(stderr, "unknown argument %s\n", argv[i]), 1;
        args[a.substr(0, eq)] = a.substr(eq + 1);
    }
    if (args["out"].empty()) return fputs("usage: convert out=PREFIX [shards=16] [keep=1] [threads=4] [seed=1] [limit=N] < data.binpack\n", stderr), 1;
    init_bitboards();
    const int count = std::stoi(args["shards"]), threads = std::stoi(args["threads"]);
    const double keep = std::stod(args["keep"]);
    const u64 seed = std::stoull(args["seed"]), limit = std::stoull(args["limit"]);

    Shards shards;
    for (int i = 0; i < count; i++) {
        std::string path = args["out"] + "." + std::to_string(i) + ".bin";
        shards.files.push_back(fopen(path.c_str(), "ab"));
        if (!shards.files.back()) return fprintf(stderr, "cannot write %s\n", path.c_str()), 1;
        shards.locks.push_back(std::make_unique<std::mutex>());
    }
    Stats st;
    std::queue<Bytes> queue;
    std::mutex lock;
    std::condition_variable wake;
    bool finished = false;
    const auto t0 = std::chrono::steady_clock::now();

    std::vector<std::thread> pool;
    for (int id = 0; id < threads; id++)
        pool.emplace_back([&, id] {
            Rng rng(seed * 104729 + id);
            std::vector<std::vector<Sample>> buffers(count);
            while (true) {
                Bytes chunk;
                {
                    std::unique_lock guard(lock);
                    wake.wait(guard, [&] { return finished || !queue.empty(); });
                    if (queue.empty()) break;
                    chunk = std::move(queue.front());
                    queue.pop();
                }
                wake.notify_all();
                decode_chunk(chunk, rng, keep, shards, buffers, st);
            }
            for (int i = 0; i < count; i++) {
                std::lock_guard guard(*shards.locks[i]);
                fwrite(buffers[i].data(), sizeof(Sample), buffers[i].size(), shards.files[i]);
            }
        });

    unsigned char head[8];
    u64 chunks = 0;
    while ((!limit || st.kept < limit) && fread(head, 1, 8, stdin) == 8) {
        if (std::memcmp(head, "BINP", 4)) { fputs("not a binpack chunk\n", stderr); break; }
        Bytes chunk(size_t(head[4] | (head[5] << 8) | (head[6] << 16)) | size_t(head[7]) << 24);
        if (fread(chunk.data(), 1, chunk.size(), stdin) != chunk.size()) break;  // cut off by a partial download
        std::unique_lock guard(lock);
        wake.wait(guard, [&] { return queue.size() < 16; });
        queue.push(std::move(chunk));
        wake.notify_all();
        if (++chunks % 2000 == 0) fprintf(stderr, "%llu chunks, %.0fM positions read, %.0fM kept, %llu broken\n", (unsigned long long)chunks, st.seen / 1e6, st.kept / 1e6, (unsigned long long)st.broken);
    }
    {
        std::lock_guard guard(lock);
        finished = true;
    }
    wake.notify_all();
    for (auto& t : pool) t.join();
    for (FILE* f : shards.files) fclose(f);
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("%llu chunks, %llu games or parts of games, %llu broken\n", (unsigned long long)chunks, (unsigned long long)st.chains.load(), (unsigned long long)st.broken.load());
    printf("%llu positions read in %.0fs: %.1f%% marked unfit, %.1f%% in check, %.1f%% capture next, %llu kept\n", (unsigned long long)st.seen.load(), s, 100.0 * st.unscored / st.seen,
           100.0 * st.checks / st.seen, 100.0 * st.noisy / st.seen, (unsigned long long)st.kept.load());
    printf("results for the side to move: %llu won, %llu drawn, %llu lost\n", (unsigned long long)st.results[2].load(), (unsigned long long)st.results[1].load(), (unsigned long long)st.results[0].load());
}
