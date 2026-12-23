# Experiments, 23 December 2026

Four attempts at something new, with what was measured. None beats Arbor's main engine. All matches use unbalanced
openings; margins are 95%.

## 1. Certainty search: predict the answer before searching

Almost every position is searched only to learn whether its value reaches a bar. A small network (`src/certainty`)
was trained on 1.1 million of Arbor's own searches to predict that answer beforehand.

- It is 98% sure in 51% of searches of depth 8-10 and 61% of depth 11-16, and then wrong about 0.6% of the time.
- Most of this comes from combining plain facts, above all earlier shallower results. The network's own estimate of
  its error added almost nothing, contrary to the idea that started this.
- The sure searches are 30% of deep searches but only 13% of the positions visited, so there is little to save.
- Four mild versions scored +2 to +19 Elo (each about +-35, 180 games). Bolder ones lost 110 to 120.

## 2. Judging search settings directly instead of by games

`tools/judge.cpp` measures how far short searches are from known values. It gives clear answers in a minute, but **it
does not predict playing strength**. It said that pruning fewer late moves cuts the error by 13% at equal cost; in 500
games that version lost 24 +- 23 Elo. Its results should not be used without games.

Also measured: the network's error at one position is still 74% correlated with its error two moves later and 56% after
four. Correcting it from small searches further up the line did not work, because small searches are less accurate than
the network alone.

## 3. Field chess: no tree, every piece a cloud (`field/`)

Mean-field theory applied to chess: each piece is a probability cloud over the board and through time, moving in the
average field of the others, with a price for each tempo. The work grows linearly with how far it looks ahead.

It finds simple forks and captures, but loses 0-48 to Stockfish limited to 1320. The reason is instructive: averaging
over the opponent's replies removes "if this, then that", which is what a search tree is for.

## 4. Dream chess: learning from imaginary games (`dream/`)

No tree, no evaluation network, no alpha-beta, no trained numbers. For each move it plays thousands of short games
against itself and learns, while it thinks, which move tends to work after the last few moves. It backs off from longer
to shorter runs of moves, as language models back off to shorter word groups. It knows the rules and piece values only.

Cost of the moves played, as a share of a full win, according to Stockfish 19 (`field/grade.py`):

| Engine | 150 positions | First 50 of them |
|---|---|---|
| Random moves | 20.5% | |
| Field chess, best version | 11.1% | |
| Dream, 1,000 games | 6.9% | |
| Dream, 5,000 games | 5.7% | 4.9% |
| Dream, 20,000 games (about 0.7 s) | 4.7% | 3.7% |
| Dream, 80,000 games | | 2.5% |
| Arbor, 1,000 positions (about 1 ms) | 3.2% | |
| Arbor, 300,000 positions (about 0.3 s) | 0.8% | |

With 6,000 imaginary games a move, against Stockfish limited in strength: 1320: 2 won, 3 drawn, 0 lost; 1700: 1 won,
2 drawn, 11 lost; 2000: 0 won, 18 lost. That is very roughly 1500.

Related work: nested rollout policy adaptation (Rosin, 2011) and last-good-reply policies in Monte Carlo Go
(Drake, 2009) also learn from playouts during the search. No engine built this way for chess turned up, but the
literature has not been searched properly.

Building: `g++ -std=c++20 -O3 -march=native -o dream_engine dream/main.cpp src/position.cpp src/movegen.cpp src/bitboard.cpp`
