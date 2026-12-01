#!/usr/bin/env bash
# Experiment A external baselines, one GPU job at a time: seed 0 of everything first, then seeds 1-2; then the
# HiT runs are evaluated, GALEN for HiT, report and slides.   bash expA/baselines_queue.sh > data/expA/logs/baselines.log 2>&1
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
L=data/expA/logs
mkdir -p $L
for s in 0 1 2; do
  for d in aifb mutag battery dbpedia wordnet; do
    for m in sbert rgcn joie sage bienc; do
      [ $m = sbert ] && [ $s != 0 ] && continue
      echo "$(date +%H:%M) $d $m s$s"
      $PY expA/baselines.py --dataset $d --method $m --seed $s > $L/base_${d}_${m}_s$s.log 2>&1 || echo "FAILED $d $m s$s"
      tail -1 $L/base_${d}_${m}_s$s.log | cut -c1-400
    done
    echo "$(date +%H:%M) train $d hit s$s"
    $PY expA/train.py --dataset $d --arm hit --seed $s > $L/train_${d}_hit_s$s.log 2>&1 || echo "FAILED $d hit s$s"
    grep -h "trained\|exists" $L/train_${d}_hit_s$s.log | tail -1
  done
done
for d in aifb mutag battery dbpedia wordnet; do
  echo "$(date +%H:%M) eval $d"
  $PY expA/evaluate.py --dataset $d > $L/eval_hit_$d.log 2>&1 || echo "FAILED eval $d"
done
echo "$(date +%H:%M) galen"
$PY expA/galen.py > $L/galen_hit.log 2>&1 || echo "FAILED galen"
$PY expA/report.py > $L/report.log 2>&1 || echo "FAILED report"
python expA/make_slides.py || echo "FAILED slides"
echo "$(date +%H:%M) done"
