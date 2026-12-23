# Experiment: search by belief instead of depth

Result: it does not work. It loses heavily to Arbor's ordinary alpha-beta search with the same network.

## Idea

No depth and no alpha-beta at the core. Every position in the tree has a value and an uncertainty. The search draws a
plausible value for each move from those beliefs, follows the best, and looks more closely at the end of that line, so
that effort goes where it might change the decision. A look is a short ordinary search. The uncertainties were fitted
to measurements: how far short searches are from searches of 150,000 positions, by the network's predicted error, and
how far other moves are behind the best one, by the move predictor's opinion.

Related earlier work: B* (Berliner, 1979), Bayesian tree search (Baum and Smith, 1997), Thompson sampling in Monte
Carlo tree search, and top-two Thompson sampling (Russo, 2016).

## Measurements

Each row is a match against ordinary search at 40,000 positions a move, same network.

| Version | Games | Won | Drawn | Lost | Elo |
|---|---|---|---|---|---|
| First version, 800 positions a look | 60 | 1 | 2 | 57 | -585 |
| 300 positions a look | 60 | 0 | 1 | 59 | -830 |
| 2,500 positions a look | 60 | 1 | 3 | 56 | -545 |
| Looks twice as deep on each visit | 60 | 5 | 14 | 41 | -241 |
| The same, very cautious final choice | 80 | 2 | 20 | 58 | -301 |
| Check: whole budget on the first ordinary search | 60 | 17 | 20 | 23 | -35 |
| Check: ordinary search with 25,600 positions only | 80 | 13 | 27 | 40 | -122 |

The last row is the telling one. The better versions start with an ordinary search of about that total size. Stopping
there would lose 122 Elo; going on to weigh beliefs loses 241 or more. The belief part does not just cost time, it
makes worse choices.

## Likely reasons

1. Alpha-beta only has to show that a move is not better than the best one. This search estimates every value, which
   takes far more work, so each estimate is shallow.
2. Taking the best of many noisy estimates favours moves that were overestimated. Allowing for uncertainty in the
   final choice did not cure that.

## What is worth keeping

The measurements themselves: predicted error and move opinions both match what long searches find. They may do more good
deciding how deep alpha-beta should look at each move than replacing it.
