#!/usr/bin/env bash
set -euo pipefail

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

echo "=== Starting CpG Analysis Pipeline (4 Cores | min_pts=1 | 100bp steps to 200kb) ==="

# Human
echo "--> Processing Human..."
python3 "${BASE_DIR}/Scripts/species_db.py" \
  -i "${BASE_DIR}/Inputs/Human/human_genome.fa" \
  -s Human \
  -o "${BASE_DIR}/Results/Human" \
  -t 4 \
  --min_pts 1 \
  --min_eps 100 \
  --max_eps 200000 \
  --step_eps 100

# Macaque
echo "--> Processing Macaque..."
python3 "${BASE_DIR}/Scripts/species_db.py" \
  -i "${BASE_DIR}/Inputs/Macaque/macaque_genome.fa" \
  -s Macaque \
  -o "${BASE_DIR}/Results/Macaque" \
  -t 4 \
  --min_pts 1 \
  --min_eps 100 \
  --max_eps 200000 \
  --step_eps 100

# Mouse
echo "--> Processing Mouse..."
python3 "${BASE_DIR}/Scripts/species_db.py" \
  -i "${BASE_DIR}/Inputs/Mouse/mouse_genome.fa" \
  -s Mouse \
  -o "${BASE_DIR}/Results/Mouse" \
  -t 4 \
  --min_pts 1 \
  --min_eps 100 \
  --max_eps 200000 \
  --step_eps 100

echo "=== Pipeline Execution Finished! ==="
