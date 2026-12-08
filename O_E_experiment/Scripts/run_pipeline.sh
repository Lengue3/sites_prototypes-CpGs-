#!/bin/bash
set -e  # Exit immediately if a command fails
cd "$(dirname "$0")"

FASTA="../../Input/chr1.fa"
OUT_DIR="../Output"
mkdir -p "$OUT_DIR"

echo "[1/5] Indexing FASTA..."
samtools faidx "$FASTA"
cut -f1,2 "${FASTA}.fai" > "$OUT_DIR/chr1.sizes"

echo "[2/5] Generating 500bp sliding windows (50bp step)..."
bedtools makewindows -g "$OUT_DIR/chr1.sizes" -w 500 -s 50 > "$OUT_DIR/windows.bed"

echo "[3/5] Extracting nucleotide and CpG counts..."
bedtools nuc -fi "$FASTA" -bed "$OUT_DIR/windows.bed" -pattern CG > "$OUT_DIR/windows_nuc.txt"

echo "[4/5] Calculating O/E ratios and generating BedGraphs..."
python calculate_oe.py

echo "[5/5] Rendering CpG protection map visualization..."
python plot_cpg_map.py

echo "Pipeline complete! Output plot saved to $OUT_DIR/chr1_cpg_protection_map.png"
