#!/usr/bin/env bash
# Play a match and print the result.
# usage: tools/match.sh ROUNDS CONCURRENCY "engine A settings" "engine B settings" [extra fastchess arguments]
# Each engine setting is in fastchess form, e.g. "cmd=./arbor name=new tc=2+0.02".
# FASTCHESS must point at the fastchess program (https://github.com/Disservin/fastchess).
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
rounds=$1 jobs=$2 a=$3 b=$4
shift 4
out=$(mktemp)
# shellcheck disable=SC2086
"${FASTCHESS:-fastchess}" -engine $a -engine $b -each option.Hash=${HASH:-16} option.Threads=1 \
    -openings file="${BOOK:-$here/books/unbalanced.epd}" format=epd order=random -srand "${SEED:-$RANDOM}" \
    -rounds "$rounds" -games 2 -repeat -concurrency "$jobs" -recover \
    -resign movecount=4 score=700 twosided=true -draw movenumber=40 movecount=8 score=10 \
    -ratinginterval 0 "$@" > "$out" 2>&1 || true
grep -iE 'illegal|disconnect|stall|loses on time|crash|warning' "$out" | sort | uniq -c | sort -rn | head -5 || true
grep -E 'Results of|^Elo:|^LLR|Games:|Ptnml|SPRT' "$out" | tail -5
rm -f "$out"
