# Arbor

A chess engine written from scratch in C++20. It has its own move generator, search, neural network and
network trainer, and it learns only from games it plays against itself. No code, network or training data
comes from another engine.

## Use it

```bash
make
./arbor
```

Arbor speaks UCI, so it works in any chess program that takes engines (Cute Chess, Arena, En Croissant and so on).
Options: `Hash`, `Threads`, `Move Overhead`, and `EvalFile` (a network file, or `hand` for the hand-written evaluation).

`make` builds for the machine it runs on. Use `make ARCH=x86-64-v3` for a program that runs on most PCs since 2013.

## Strength

Measured on 4 cores of a 2.1 GHz cloud machine, one thread per engine, from unbalanced openings played with both colours.

| Opponent | Games | Won | Drawn | Lost | Score |
|---|---|---|---|---|---|
| Stockfish 19 with 1/100 of the thinking time (800 positions a move against 200,000) | 60 | 54 | 4 | 2 | 93% |
| Stockfish 19 limited to a rating of 3000, 1 second + 0.01 a move | 80 | 25 | 12 | 43 | 39% |

The aim is to keep beating Stockfish while shrinking its handicap.

## How it works

- **Board** (`position`, `movegen`, `bitboard`): bitboards, strictly legal move generation, copy instead of undo.
- **Search** (`search`, `tt`): principal variation search with a shared hash table, null-move and futility pruning,
  late move reductions, singular extensions, and move ordering learned from history. Threads share the hash table.
- **Network** (`nnue`): 768 inputs per side, mirrored by king side, 256 hidden units per side, 8 outputs by piece
  count. It is updated move by move instead of recomputed.
- **Hand-written evaluation** (`eval`): used to play the very first training games, and when no network is loaded.
- **Learning** (`datagen`, `tools/train.cpp`, `tools/improve.sh`): play games, train on the scores the search gave,
  and keep the new network only if it wins a match against the old one.

## Tests

```bash
make test
```

This checks move generation against known position counts, network updates against full recomputation, and the search
on mates and draws. `./arbor bench` prints a node count that changes only when the search or network changes.

## Match and training tools

`tools/match.sh` and `tools/improve.sh` need [fastchess](https://github.com/Disservin/fastchess); set `FASTCHESS` to its path.
The openings in `books/` are random, and were filtered with Stockfish to give one side a small edge.
Stockfish is used for that and as an opponent, and for nothing else.
