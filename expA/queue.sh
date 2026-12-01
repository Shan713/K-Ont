#!/usr/bin/env bash
# Experiment A full run, one GPU job at a time: seed 0 of every dataset first (early read-out), then seeds 1-2,
# then evaluation, GALEN, report.   bash expA/queue.sh > data/expA/logs/queue.log 2>&1
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
L=data/expA/logs
mkdir -p $L
for s in 0 1 2; do
  for d in aifb mutag battery wordnet dbpedia; do
    for a in kont bx ont; do
      echo "$(date +%H:%M) train $d $a s$s"
      $PY expA/train.py --dataset $d --arm $a --seed $s > $L/train_${d}_${a}_s$s.log 2>&1 || echo "FAILED $d $a s$s"
      grep -h "trained\|exists" $L/train_${d}_${a}_s$s.log | tail -1
    done
  done
done
for d in aifb mutag battery wordnet dbpedia; do
  echo "$(date +%H:%M) eval $d"
  $PY expA/evaluate.py --dataset $d > $L/eval_$d.log 2>&1 || echo "FAILED eval $d"
done
echo "$(date +%H:%M) galen"
$PY expA/galen.py > $L/galen.log 2>&1 || echo "FAILED galen"
$PY expA/report.py > $L/report.log 2>&1 || echo "FAILED report"
echo "$(date +%H:%M) done"
