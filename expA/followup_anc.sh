#!/usr/bin/env bash
# Experiment A follow-up: K-Ont + ancestor rows on DBpedia (type-inference gap), 3 seeds, then eval, GALEN, report.
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
L=data/expA/logs
for s in 0 1 2; do
  echo "$(date +%H:%M) train dbpedia kanc s$s"
  $PY expA/train.py --dataset dbpedia --arm kanc --seed $s > $L/train_dbpedia_kanc_s$s.log 2>&1 || echo "FAILED kanc s$s"
  grep -h "trained\|exists" $L/train_dbpedia_kanc_s$s.log | tail -1
done
echo "$(date +%H:%M) eval dbpedia"; $PY expA/evaluate.py --dataset dbpedia > $L/eval_dbpedia_kanc.log 2>&1 || echo "FAILED eval"
echo "$(date +%H:%M) galen"; $PY expA/galen.py > $L/galen_kanc.log 2>&1 || echo "FAILED galen"
$PY expA/report.py > $L/report.log 2>&1 || echo "FAILED report"
echo "$(date +%H:%M) done"
