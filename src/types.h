// Basic types: squares, pieces, moves, scores.
#pragma once
#include <cstdint>
#include <cstdlib>
#include <string>

using u8 = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;
using i8 = int8_t;
using i16 = int16_t;
using i32 = int32_t;
using i64 = int64_t;

enum Color : int { WHITE, BLACK };
constexpr Color operator~(Color c) { return Color(c ^ 1); }

enum PieceType : int { PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING, NO_TYPE };

// A piece is type * 2 + color, so NO_PIECE has type NO_TYPE.
using Piece = int;
constexpr Piece NO_PIECE = 12;
constexpr Piece make_piece(Color c, PieceType t) { return t * 2 + c; }
constexpr PieceType type_of(Piece p) { return PieceType(p >> 1); }
constexpr Color color_of(Piece p) { return Color(p & 1); }

// a1 = 0, h1 = 7, a8 = 56.
using Square = int;
constexpr Square NO_SQ = 64;
constexpr int file_of(Square s) { return s & 7; }
constexpr int rank_of(Square s) { return s >> 3; }
constexpr Square make_square(int f, int r) { return r * 8 + f; }
constexpr Square relative(Color c, Square s) { return s ^ (c * 56); }

enum CastlingRight : u8 { WK = 1, WQ = 2, BK = 4, BQ = 8 };

// from: bits 0-5, to: bits 6-11, promotion piece - KNIGHT: bits 12-13, kind: bits 14-15.
struct Move {
    enum Kind : u16 { NORMAL = 0, PROMO = 1 << 14, EP = 2 << 14, CASTLE = 3 << 14 };
    u16 v = 0;

    constexpr Move() = default;
    constexpr explicit Move(u16 raw) : v(raw) {}
    constexpr Move(Square from, Square to, Kind k = NORMAL, PieceType promo = KNIGHT)
        : v(u16(from | (to << 6) | ((promo - KNIGHT) << 12) | k)) {}

    constexpr Square from() const { return v & 63; }
    constexpr Square to() const { return (v >> 6) & 63; }
    constexpr int from_to() const { return v & 4095; }
    constexpr Kind kind() const { return Kind(v & 0xC000); }
    constexpr bool is_promo() const { return kind() == PROMO; }
    constexpr PieceType promo() const { return PieceType(((v >> 12) & 3) + KNIGHT); }
    constexpr explicit operator bool() const { return v != 0; }
    constexpr bool operator==(const Move& o) const { return v == o.v; }
    constexpr bool operator!=(const Move& o) const { return v != o.v; }
};
constexpr Move NULL_MOVE{};

struct MoveList {
    Move moves[256];
    int size = 0;
    void add(Move m) { moves[size++] = m; }
    const Move* begin() const { return moves; }
    const Move* end() const { return moves + size; }
    bool contains(Move m) const {
        for (Move x : *this) if (x == m) return true;
        return false;
    }
};

constexpr int MAX_PLY = 200;
constexpr int INF = 32000;
constexpr int MATE = 31000;
constexpr int MATE_BOUND = MATE - MAX_PLY;  // any |score| at or above this is a forced mate
constexpr int NO_SCORE = 32100;

inline bool is_mate_score(int s) { return std::abs(s) >= MATE_BOUND; }

inline std::string square_name(Square s) {
    return {char('a' + file_of(s)), char('1' + rank_of(s))};
}
inline std::string move_name(Move m) {
    if (!m) return "0000";
    std::string s = square_name(m.from()) + square_name(m.to());
    if (m.is_promo()) s += "nbrq"[m.promo() - KNIGHT];
    return s;
}

// Small fast PRNG (splitmix64).
struct Rng {
    u64 s;
    explicit Rng(u64 seed) : s(seed) {}
    u64 next() {
        u64 z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    int below(int n) { return int((unsigned __int128)next() * n >> 64); }
};
