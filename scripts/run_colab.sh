#!/usr/bin/env bash
set -euo pipefail

DATASET_ROOT="${1:-/content/mvtec_ad}"
OUTPUT_DIR="${2:-results/experiment}"
DEVICE="${3:-cuda}"
BATCH_SIZE="${4:-4}"

python -m src.audit --data-root "$DATASET_ROOT" --output results/dataset_audit.json

for SEED in 42 52 62; do
  echo "Running seed ${SEED} on ${DEVICE}..."
  python -m src.experiment \
    --data-root "$DATASET_ROOT" \
    --output-dir "$OUTPUT_DIR" \
    --seed "$SEED" \
    --batch-size "$BATCH_SIZE" \
    --device "$DEVICE" \
    --robustness
done

python -m src.analyze_results \
  --inputs "$OUTPUT_DIR/metrics/seed_results_42.csv" \
           "$OUTPUT_DIR/metrics/seed_results_52.csv" \
           "$OUTPUT_DIR/metrics/seed_results_62.csv" \
  --scores-root "$OUTPUT_DIR/scores" \
  --output-dir results/analysis

python -m src.plots --csv results/analysis/summary_by_category_and_macro.csv

echo "Completed. Review results/ and run metadata before reporting any values."
