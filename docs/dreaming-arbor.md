# Experiment: Arbor with dreams

Result: it does not help. Every version with dreams plays worse than plain Arbor.

## Idea

The dream engine (branch `field-chess`) chooses moves by playing thousands of imaginary games against itself and
remembering which move tends to work after the last few moves. It looks far along likely lines but understood only
material. Here Arbor lends it its move predictor to guide the dreams and its network to judge where they end. Arbor
spends part of its budget dreaming, then searches as usual, with the habits it learned helping to order quiet moves
(`src/habits.h`, `Worker::dream`). The search can also teach habits itself.

## Matches

Each against the same program with habits switched off, 8,000 positions a move; positions visited in dreams count.

| Version | Budget for dreams | Games | Elo |
|---|---|---|---|
| Habits from the search only | 0 | 220 | -19 +- 36 |
| Habits from dreams only | 15% | 220 | -62 +- 36 |
| Both | 15% | 220 | -92 +- 37 |
| Both | 40% | 220 | -174 +- 43 |
| Search only, a quarter of the weight | 0 | 400 | 0 +- 26 |
| Both, a quarter of the weight | 5% | 400 | -24 +- 26 |
| The same, dreams of 24 plies | 5% | 400 | -37 +- 28 |
| Dreams only, less adventurous, a quarter of the weight | 5% | 400 | -37 +- 26 |

Equal positions flatters dreams, because a position in a dream takes longer than one in the search.

## Why, most likely

The search already keeps tables of which moves work after which, filled from a hundred times more examples, each
checked against the best replies it could find. A dream's result depends on everything both sides happened to play in
it. So the dreams mostly add noise to something Arbor knows better already.
