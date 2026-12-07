#!/bin/bash
# Every KuaiRand-1K model in the results table. Run from the repository root, after
#   python -m src.prepare --name 1kr
# Results: runs/<name>/result.json, logs: runs/log_<name>.txt.
set -e
PY=${PY:-python}
mkdir -p runs
run() { n=$1; shift; echo "$(date +%T) $n"; $PY -m src.train --data 1kr --id-dropout 0.5 --name $n "$@" > runs/log_$n.txt 2>&1; }
FB="--history-label all --rich-history"   # feedback-aware history

for s in 0 1 2; do
  # original history: the user's last 50 long views
  run reg_drop50_none_s$s --history none --epochs 2 --evals-per-epoch 4 --seed $s
  run reg_drop50_sum_s$s  --history sum  --epochs 2 --evals-per-epoch 4 --seed $s
  run reg_drop50_din_s$s  --history din  --epochs 2 --evals-per-epoch 4 --seed $s
  # feedback-aware history: the last 50 impressions, each with the user's response and its age
  run fb_all_sum_s$s --history sum $FB --epochs 2 --evals-per-epoch 4 --seed $s
  run fb_all_din_s$s --history din $FB --epochs 2 --evals-per-epoch 4 --seed $s
  # learning rate from the parameter search
  run tuned_none_s$s --history none    --lr 0.003 --epochs 2 --seed $s
  run tuned_sum_s$s  --history sum $FB --lr 0.003 --epochs 1 --evals-per-epoch 2 --seed $s
  run tuned_din_s$s  --history din $FB --lr 0.003 --epochs 1 --evals-per-epoch 2 --seed $s
done
# strictness check: history items from the last 5 minutes are hidden
run fbstrict_sum_s0 --history sum $FB --min-gap-s 300 --epochs 2 --evals-per-epoch 4
run fbstrict_din_s0 --history din $FB --min-gap-s 300 --epochs 2 --evals-per-epoch 4

# gradient-boosted trees
$PY -m src.baseline --data 1kr --features flat > runs/log_lgbm_flat_s0.txt 2>&1
$PY -m src.baseline --data 1kr --features hist > runs/log_lgbm_hist_s0.txt 2>&1
