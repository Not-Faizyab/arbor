# Arbor

A chess engine written from scratch in C++20. It has its own move generator, search, neural network and
network trainer. No code or network comes from another engine.

The default network `nets/arbor.net` is trained by Arbor's own trainer on public game data from the
[Leela Chess Zero](https://lczero.org) project, as published in
[official-stockfish/master-binpacks](https://huggingface.co/datasets/official-stockfish/master-binpacks) under the
[Open Database License](https://opendatacommons.org/licenses/odbl/1-0/). `nets/selfplay.net` is trained only on games
Arbor played against itself. It is a smaller network, so it needs its own build:

```bash
make clean && make NET=nets/selfplay.net POLICY= EXTRA="-DARBOR_HIDDEN=256 -DARBOR_REGIONS=1"
```

## Use it

```bash
make
./arbor
```

Arbor speaks UCI, so it works in any chess program that takes engines (Cute Chess, Arena, En Croissant and so on).
Options: `Hash`, `Threads`, `Move Overhead`, and `EvalFile` (a network file, or `hand` for the hand-written evaluation).

`make` builds for the machine it runs on. Use `make ARCH=x86-64-v3` for a program that runs on most PCs since 2013.

On Windows with MSYS2, from Git Bash:

```bash
g++ -std=c++20 -O3 -march=native -ffp-contract=off -DNDEBUG -DARBOR_VERSION='"0.1"' -DARBOR_NET='"nets/arbor.net"' -DARBOR_POLICY='"nets/arbor.policy"' -Wa,-muse-unaligned-vector-move -static -Wl,--stack,16777216 -o arbor.exe src/*.cpp
```

## Strength

Measured on 4 cores of a 2.1 GHz cloud machine, one thread per engine, from unbalanced openings played with both colours.

| Opponent | Games | Won | Drawn | Lost | Score |
|---|---|---|---|---|---|
| Stockfish 19 at full strength, equal time, 1 second + 0.01 a move | 100 | 13 | 22 | 65 | 24% |
| Stockfish 19 with about 1/30 of the thinking time (2,700 positions a move against 100,000), earlier network | 32 | 28 | 4 | 0 | 94% |

The aim is to beat Stockfish at full strength. These are short matches, so the scores are rough.

## How it works

- **Board** (`position`, `movegen`, `bitboard`): bitboards, strictly legal move generation, copy instead of undo.
- **Search** (`search`, `tt`): principal variation search with a shared hash table, null-move and futility pruning,
  late move reductions, singular extensions, and move ordering learned from history. Threads share the hash table.
- **Network** (`nnue`): 768 inputs per side for each of 4 king regions, mirrored by king side, 768 hidden units per
  side, then small layers of 16 and 32 chosen by piece count. The first layer is updated move by move.
- **Move predictor** (`policy`, `tools/train_policy.cpp`): guesses the best quiet move from the evaluation network's
  own first layer, so it costs little. It orders moves, and spends search depth by -log(probability) as in
  [Enhanced Realization Probability Search](https://dke.maastrichtuniversity.nl/m.winands/documents/ERPS.pdf)
  (Winands and Bjornsson). [Giraffe](https://arxiv.org/abs/1509.01549) (Lai) used a separate network for the same purpose.
  It gained 29 +- 19 Elo over 600 games at 1 second + 0.01.
- **Doubt predictor** (`policy`): guesses how far off the evaluation is likely to be, from the evaluation network's last
  layers. Pruning margins shrink where the evaluation can be trusted and widen where it cannot. On held-out positions
  the surest fifth is off by 31 centipawns on average and the least sure by 233.
- **Tuning** (`params.h`, `tools/tune.cpp`): the numbers in the search can be tuned by self-play.
- **Hand-written evaluation** (`eval`): used to play the very first training games, and when no network is loaded.
- **Learning from itself** (`datagen`, `tools/improve.sh`): play games, train on the scores the search gave, and keep
  the new network only if it wins a match against the old one.
- **Learning from public data** (`tools/convert.cpp`): decode published training files into Arbor's own samples.
- **Trainer** (`tools/train.cpp`): plain C++ on the CPU, with no outside libraries.

## Proving a draw

Ordinary search looks a limited distance ahead, so it can keep reporting a big advantage in a position where nothing
can ever happen. The `prove` command answers a different question: is there a closed set of positions that the
defender never has to leave? Every attacker move must stay inside the set, and the defender must always have a reply
that does. If such a set exists the defender cannot lose, and that is a proof, not an evaluation.

```
position fen 8/p7/kpP5/qrp1b3/rpP2b2/pP4b1/P3K3/8 w - - 0 1
prove 100000 proof.txt
White cannot lose: proven with a closed set of 10401 positions
```

This is Penrose's position. Stockfish 19 scored it -8.15 for White after 26 million positions. The proof takes about
0.03 seconds. `tools/check_certificate.py proof.txt` checks the result with python-chess, which shares no code with Arbor.

`tests/fortresses.txt` holds 240 random positions proven this way. On samples of them, searching a million positions each:

| Kind of position | Sample | Stockfish 19 sees +1 or more | Arbor's search sees +1 or more |
|---|---|---|---|
| Sealed pawn wall, attacker has extra rooks | 60 | 48% | 97% |
| Blockade, attacker has only bishops of the wrong colour | 150 | 0% | not measured |

Limits, as measured:

- It proves only positions that are sealed or nearly so. In ordinary blockades the attacker can sacrifice to break
  in, and it proved none of the 600 tried.
- A version that let the search judge such breaks was tried and removed. Where it disagreed with Stockfish by a pawn
  or more, playing the positions out favoured Stockfish 7 times out of 7.
- It is a separate command. The search does not use it yet, so it does not affect playing strength.

Earlier work: Eiko Bleicher's Freezer solves blocked endings from restrictions supplied in advance, and Guid and Bratko
studied detecting fortresses from how search scores behave.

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

## Licence

Arbor is free software under the [GNU General Public License, version 3](LICENSE).
Much of its code was written with the help of AI (Claude).
