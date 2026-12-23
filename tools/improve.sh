#!/usr/bin/env bash
# Improve the network by self-play: generate games with the current network, train a new one on recent
# games, and keep it only if it wins a match against the current one.
#
# usage: tools/improve.sh FIRST_ROUND LAST_ROUND
# settings (environment): GEN_SECONDS=1200 NODES=1500 MILLION=60 KEEP=4 WDL=0 LR=0.001 MATCH_ROUNDS=150 MATCH_NODES=15000 THREADS=4
# FASTCHESS must point at the fastchess program.
set -euo pipefail
cd "$(dirname "$0")/.."
first=$1 last=$2
: "${GEN_SECONDS:=1200}" "${NODES:=1500}" "${MILLION:=60}" "${KEEP:=4}" "${WDL:=0}" "${LR:=0.001}"
: "${MATCH_ROUNDS:=150}" "${MATCH_NODES:=15000}" "${THREADS:=4}"
mkdir -p data nets build
# The self-play network is smaller than the default one.
size="-DARBOR_HIDDEN=256 -DARBOR_REGIONS=1"
make -B EXTRA="$size" build/train > /dev/null
make EXTRA="$size" EXE=build/arbor-loop NET= POLICY= build/arbor-loop > /dev/null
best=nets/selfplay.net

for ((k = first; k <= last; k++)); do
    echo "== round $k: generating games, $(date -u +%H:%M)"
    ./build/arbor-loop datagen out="data/g$k.bin" seconds="$GEN_SECONDS" nodes="$NODES" seed=$((k + 100)) \
        positions=1000000000 threads="$THREADS" net="$([ -f $best ] && echo $best || echo hand)" | tail -1

    # Train on the most recent rounds.
    files=
    for ((i = k; i >= 0 && i > k - KEEP; i--)); do [ -f "data/g$i.bin" ] && files="data/g$i.bin${files:+,$files}"; done
    new="build/round$k.net"
    ./build/train out="$new" data="$files" million="$MILLION" save="$MILLION" batch=8192 lr="$LR" wdl="$WDL" threads="$THREADS" | tail -1

    old_setting=hand; [ -f $best ] && old_setting=$best
    result=$(SEED=$k tools/match.sh "$MATCH_ROUNDS" "$THREADS" \
        "cmd=./build/arbor-loop name=new tc=inf nodes=$MATCH_NODES option.EvalFile=$new" \
        "cmd=./build/arbor-loop name=old tc=inf nodes=$MATCH_NODES option.EvalFile=$old_setting")
    echo "$result" | grep -E 'Elo:|Games:'
    points=$(echo "$result" | sed -n 's/.*(\([0-9.]*\) %).*/\1/p' | tail -1)
    if awk "BEGIN { exit !(${points:-0} > 50.5) }"; then
        cp "$new" $best
        echo "== round $k: kept"
    else
        echo "== round $k: rejected"
    fi
done
