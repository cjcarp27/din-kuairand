#!/bin/bash
# The KuaiRand-27K models in the results table. Run from the repository root, after
#   python -m src.prepare --raw KuaiRand-27K/data --name 27k
# One model at a time: each holds about 30 GB of memory.
set -e
PY=${PY:-python}
mkdir -p runs
run() { n=$1; shift; echo "$(date +%T) $n"; $PY -m src.train --data 27k --batch-size 16384 --id-dropout 0.5 --name $n "$@" > runs/log_$n.txt 2>&1; }
FB="--history-label all --rich-history"

run big2_none_s0 --history none --epochs 2
run big_sum_s0   --history sum  --epochs 2 --id-dropout 0   # these two were trained without ID dropout
run big_din_s0   --history din  --epochs 2 --id-dropout 0
run big2_fb_sum_s0 --history sum $FB --epochs 1 --evals-per-epoch 2
run big2_fb_din_s0 --history din $FB --epochs 1 --evals-per-epoch 2
run big2_fbstrict_din_s0 --history din $FB --min-gap-s 300 --epochs 1 --evals-per-epoch 2
