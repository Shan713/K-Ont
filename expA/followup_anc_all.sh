#!/usr/bin/env bash
# Experiment A follow-up, part 2: K-Ont + ancestor rows on the other four datasets, 3 seeds; then eval, GALEN, report.
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
L=data/expA/logs
for s in 0 1 2; do
  for d in aifb mutag battery wordnet; do
    echo "$(date +%H:%M) train $d kanc s$s"
    $PY expA/train.py --dataset $d --arm kanc --seed $s > $L/train_${d}_kanc_s$s.log 2>&1 || echo "FAILED $d kanc s$s"
    grep -h "trained\|exists" $L/train_${d}_kanc_s$s.log | tail -1
  done
done
for d in aifb mutag battery wordnet; do
  echo "$(date +%H:%M) eval $d"; $PY expA/evaluate.py --dataset $d > $L/eval_${d}_kanc.log 2>&1 || echo "FAILED eval $d"
done
echo "$(date +%H:%M) galen"; $PY expA/galen.py > $L/galen_kanc_all.log 2>&1 || echo "FAILED galen"
$PY expA/report.py > $L/report.log 2>&1 || echo "FAILED report"
python expA/make_slides.py > $L/slides.log 2>&1 || echo "FAILED slides"
echo "$(date +%H:%M) done"
