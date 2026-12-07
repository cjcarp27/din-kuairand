#!/bin/bash
# One-at-a-time parameter search on KuaiRand-1K, judged on validation only.
# Run from the repository root. Three queues run side by side.
PY=${PY:-python}
mkdir -p runs
run() { n=$1; shift; $PY -m src.train --data 1kr --history din --history-label all --rich-history \
          --epochs 1 --evals-per-epoch 2 --name $n "$@" > runs/log_$n.txt 2>&1; echo "$(date +%T) $n"; }
lg() { t=$1; shift; $PY -m src.baseline --data 1kr --features hist --tag $t "$@" > runs/log_lgbm_hist${t}_s0.txt 2>&1; echo "$(date +%T) lgbm$t"; }
D="--id-dropout 0.5"
( run hp_base_s0 $D; run hp_lr3e-4_s0 $D --lr 0.0003; run hp_lr3e-3_s0 $D --lr 0.003; run hp_lr6e-3_s0 $D --lr 0.006
  run hp_lr1e-2_s0 $D --lr 0.01; run hp_len20_s0 $D --max-len 20; run hp_len100_s0 $D --max-len 100; run hp_len200_s0 $D --max-len 200 ) &
( run hp_drop0_s0 --id-dropout 0; run hp_drop25_s0 --id-dropout 0.25; run hp_drop75_s0 --id-dropout 0.75
  run hp_emb05_s0 $D --emb-scale 0.5; run hp_emb2_s0 $D --emb-scale 2; run hp_wide_s0 $D --hidden 512,256,128 ) &
( lg _leaves63 --leaves 63; lg _leaves1023 --leaves 1023; lg _lr05 --lr 0.05; lg _minleaf50 --min-leaf 50; lg _minleaf1000 --min-leaf 1000 ) &
wait
