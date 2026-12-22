#!/usr/bin/env bash
# Benchmark du README : 2 jeux x 2 modèles x 3 graines, plus les références sans
# apprentissage, évalués sur le test. Prévu pour une machine avec GPU.
#
#   bash scripts/benchmark.sh
#   # essai rapide, hors du dossier versionné et sans toucher au README :
#   EPOCHS=1 LIMIT=2 SEEDS="0 1" RUNS=tmp/runs RESULTS=tmp/results README= bash scripts/benchmark.sh
#
# Les poids et figures restent dans RUNS (ignoré par git). RESULTS (versionné)
# reçoit les metrics.json et, pour la première graine, les prédictions et le GIF.
set -euo pipefail
cd "$(dirname "$0")/.."

EPOCHS="${EPOCHS:-100}"
DEVICE="${DEVICE:-auto}"
SEEDS="${SEEDS:-0 1 2}"
RUNS="${RUNS:-runs}"
RESULTS="${RESULTS:-results}"
README="${README-README.md}"
LIMIT="${LIMIT:-}"
FIRST_SEED="${SEEDS%% *}"

python -m maison3d.baselines --out "$RESULTS" ${LIMIT:+--limit "$LIMIT"}

for dataset in simple complexe; do
  for model in pointnet pointnet2; do
    for seed in $SEEDS; do
      name="${dataset}-${model}-graine${seed}"
      run="$RUNS/$name"
      python -m maison3d.train --dataset "$dataset" --model "$model" --seed "$seed" \
        --epochs "$EPOCHS" --device "$DEVICE" --out "$run" ${LIMIT:+--limit "$LIMIT"}
      python -m maison3d.evaluate --checkpoint "$run/best.pt" --split test \
        --device "$DEVICE" --gif ${LIMIT:+--limit "$LIMIT"}
      mkdir -p "$RESULTS/$name"
      cp "$run/eval-test/metrics.json" "$RESULTS/$name/"
      if [ "$seed" = "$FIRST_SEED" ]; then
        cp "$run/eval-test/predictions.npz" "$run/eval-test/prediction.gif" "$RESULTS/$name/"
      fi
    done
  done
done

python scripts/results_table.py "$RESULTS" ${README:+--write "$README"}
