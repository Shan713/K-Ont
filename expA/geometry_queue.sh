#!/usr/bin/env bash
# Geometry decision test (hyperbolic vs Euclidean; same rows, steps, loss; start checkpoint and dimension as controls)
# and five more prominent baselines (TransE, RotatE, ComplEx, CompGCN, GAT). One GPU job at a time; seed 0 first.
#   bash expA/geometry_queue.sh > data/expA/logs/geometry.log 2>&1
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
L=data/expA/logs
mkdir -p $L
for s in 0 1 2; do
  for d in aifb mutag dbpedia wordnet battery; do
    for m in hyp_sb euc_ont hyp_ont hyp32 euc32 transe rotate complex compgcn gat; do
      echo "$(date +%H:%M) $d $m s$s"
      $PY expA/baselines.py --dataset $d --method $m --seed $s > $L/base_${d}_${m}_s$s.log 2>&1 || echo "FAILED $d $m s$s"
      tail -1 $L/base_${d}_${m}_s$s.log | cut -c1-300
    done
  done
done
$PY expA/report.py > $L/report.log 2>&1 || echo "FAILED report"
echo "$(date +%H:%M) done"
