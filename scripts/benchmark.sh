#!/usr/bin/env bash
# Entraîne et évalue les 4 combinaisons (jeu x modèle), puis affiche le tableau
# des résultats à reporter dans le README. Prévu pour une machine avec GPU.
#
#   bash scripts/benchmark.sh            # 100 époques
#   EPOCHS=20 bash scripts/benchmark.sh  # plus court
set -euo pipefail
cd "$(dirname "$0")/.."

EPOCHS="${EPOCHS:-100}"
DEVICE="${DEVICE:-auto}"

for dataset in simple complexe; do
  for model in pointnet pointnet2; do
    run="runs/${dataset}-${model}"
    python -m maison3d.train --dataset "$dataset" --model "$model" \
      --epochs "$EPOCHS" --device "$DEVICE" --out "$run"
    python -m maison3d.evaluate --checkpoint "$run/best.pt" --split test \
      --device "$DEVICE" --gif
  done
done

python scripts/results_table.py runs
