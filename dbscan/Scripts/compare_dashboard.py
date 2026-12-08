#!/usr/bin/env python3
import os
import sys
import re
import gzip
import argparse
import numpy as np
import matplotlib.pyplot as plt

# Path resolution
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DBSCAN_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
PROJECT_ROOT = os.path.abspath(os.path.join(DBSCAN_DIR, ".."))

DEFAULT_INPUT_DIRS = [
    os.path.join(DBSCAN_DIR, "Inputs"),
    os.path.join(DBSCAN_DIR, "Input"),
    os.path.join(PROJECT_ROOT, "Input")
]
DEFAULT_ANNOT_DIR = os.path.join(DBSCAN_DIR, "Human_annotations")
DEFAULT_OUTPUT_DIR = os.path.join(DBSCAN_DIR, "Results", "Cluster_Decay")


def resolve_fasta(cli_fasta):
    if cli_fasta:
        return os.path.abspath(cli_fasta)
    for cdir in DEFAULT_INPUT_DIRS:
        if os.path.exists(cdir):
            files = [f for f in os.listdir(cdir) if f.endswith(('.fa', '.fasta'))]
            if files:
                return os.path.join(cdir, files[0])
    print("Error: No .fa/.fasta file found in Inputs or Input directories.")
    sys.exit(1)


def load_bed_intervals(bed_path, target_chrom=None, pad_bp=0):
    intervals = []
    if not bed_path or not os.path.exists(bed_path):
        return intervals

    open_fn = gzip.open if bed_path.endswith('.gz') else open
    norm_target = target_chrom if target_chrom and target_chrom.startswith('chr') else f"chr{target_chrom}" if target_chrom else None

    with open_fn(bed_path, 'rt') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith(('#', 'track', 'browser')):
                continue
            parts = line.split()
            if len(parts) >= 3:
                chrom = parts[0]
                norm_chrom = chrom if chrom.startswith('chr') else f"chr{chrom}"
                if norm_target and norm_chrom.lower() != norm_target.lower():
                    continue
                try:
                    start = max(0, int(parts[1]) - pad_bp)
                    end = int(parts[2]) + pad_bp
                    if start < end:
                        intervals.append((start, end))
                except ValueError:
                    continue
    return intervals


def merge_intervals(intervals):
    if not intervals:
        return np.empty((0, 2), dtype=np.int64)

    sorted_intervals = sorted(intervals, key=lambda x: x[0])
    merged = []
    curr_start, curr_end = sorted_intervals[0]

    for s, e in sorted_intervals[1:]:
        if s <= curr_end:
            curr_end = max(curr_end, e)
        else:
            merged.append((curr_start, curr_end))
            curr_start, curr_end = s, e
    merged.append((curr_start, curr_end))

    return np.array(merged, dtype=np.int64)


def mask_positions(positions, merged_intervals):
    if len(positions) == 0 or len(merged_intervals) == 0:
        return positions, np.zeros(len(positions), dtype=bool)

    starts = merged_intervals[:, 0]
    ends = merged_intervals[:, 1]

    idx = np.searchsorted(starts, positions, side='right') - 1
    is_masked = (idx >= 0) & (positions < ends[idx])

    return positions[~is_masked]


def extract_cpg_positions(fasta_path):
    print(f"Reading FASTA file from: {fasta_path}")
    chrom_name = "chr1"
    sequence_chunks = []

    with open(fasta_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith('>'):
                chrom_name = line[1:].split()[0]
            else:
                sequence_chunks.append(line)

    full_seq_raw = "".join(sequence_chunks)
    print(f"  - Loaded sequence for '{chrom_name}' ({len(full_seq_raw):,} bp)")

    cpg_upper = np.array([m.start() for m in re.finditer(r'CG', full_seq_raw)], dtype=np.int64)
    cpg_all = np.array([m.start() for m in re.finditer(r'CG', full_seq_raw.upper())], dtype=np.int64)

    return chrom_name, cpg_all, cpg_upper


def compute_sweep(pos, eps_range, min_pts=1):
    pos = np.sort(pos)
    if min_pts <= 1:
        gaps = np.diff(pos)
        sorted_gaps = np.sort(gaps)
        n_bridged = np.searchsorted(sorted_gaps, eps_range, side='right')
        counts = len(pos) - n_bridged
    else:
        counts_list = []
        for eps in eps_range:
            left = np.searchsorted(pos, pos - eps, side='left')
            right = np.searchsorted(pos, pos + eps, side='right')
            is_core = (right - left) >= min_pts
            core_pos = pos[is_core]
            n_core = len(core_pos)
            if n_core == 0:
                counts_list.append(0)
            else:
                core_gaps = np.diff(core_pos)
                n_clusters = n_core - np.sum(core_gaps <= eps)
                counts_list.append(n_clusters)
        counts = np.array(counts_list, dtype=np.int64)

    decay_rate = -np.gradient(counts, eps_range)
    decay_rate = np.clip(decay_rate, a_min=0, a_max=None)
    return counts, decay_rate


def main():
    parser = argparse.ArgumentParser(description="4-Way DBSCAN Comparison Dashboard")
    parser.add_argument("-i", "--fasta", help="Input FASTA path")
    parser.add_argument("--cpgi", default=os.path.join(DEFAULT_ANNOT_DIR, "cpgIslands_chr1_hg38.bed"), help="CpG Islands BED")
    parser.add_argument("--repeats", default=os.path.join(DEFAULT_ANNOT_DIR, "repeats_chr1_hg38.bed"), help="Repeats BED")
    parser.add_argument("-o", "--output_dir", default=DEFAULT_OUTPUT_DIR, help="Output directory")
    parser.add_argument("--max_eps", type=int, default=200, help="Max epsilon in bp")
    parser.add_argument("--step_eps", type=int, default=1, help="Epsilon step")
    parser.add_argument("--min_pts", type=int, default=1, help="Min points")

    args = parser.parse_args()

    fasta_path = resolve_fasta(args.fasta)

    chrom_name, cpg_all, cpg_upper = extract_cpg_positions(fasta_path)
    eps_range = np.arange(args.step_eps, args.max_eps + args.step_eps, args.step_eps)

    conditions = [
        {"name": "1. Unmasked Control", "pad": None, "repeat_bed": False, "soft": False, "color": "#2563eb"},
        {"name": "2. Cores + Repeats", "pad": 0, "repeat_bed": True, "soft": False, "color": "#d97706"},
        {"name": "3. Cores + Shores (±2kb) + Repeats + Softmasked", "pad": 2000, "repeat_bed": True, "soft": True, "color": "#10b981"},
        {"name": "4. Cores + Shores + Shelves (±4kb) + Repeats + Softmasked", "pad": 4000, "repeat_bed": True, "soft": True, "color": "#8b5cf6"},
    ]

    results = []

    print("\nProcessing 4 Masking Conditions...")
    for cond in conditions:
        pos = cpg_upper if cond["soft"] else cpg_all.copy()

        intervals = []
        if cond["pad"] is not None and args.cpgi:
            intervals.extend(load_bed_intervals(args.cpgi, target_chrom=chrom_name, pad_bp=cond["pad"]))
        if cond["repeat_bed"] and args.repeats:
            intervals.extend(load_bed_intervals(args.repeats, target_chrom=chrom_name, pad_bp=0))

        if intervals:
            merged = merge_intervals(intervals)
            pos = mask_positions(pos, merged)

        counts, decay_rate = compute_sweep(pos, eps_range, min_pts=args.min_pts)
        results.append({
            "name": cond["name"],
            "color": cond["color"],
            "cpg_count": len(pos),
            "counts": counts,
            "decay_rate": decay_rate
        })
        print(f"  [{cond['name']}] Remaining CpGs: {len(pos):,}")

    os.makedirs(args.output_dir, exist_ok=True)

    fig, axes = plt.subplots(4, 2, figsize=(14, 12), sharex=True)
    fig.suptitle(f"CpG 1D DBSCAN Dynamics Comparison (1–{args.max_eps} bp, min_pts={args.min_pts}): {chrom_name}", fontsize=13, fontweight='bold', y=0.99)

    for i, res in enumerate(results):
        ax_left = axes[i, 0]
        ax_right = axes[i, 1]

        ax_left.plot(eps_range, res["counts"], linewidth=1.5, color=res["color"])
        ax_left.set_title(f"{res['name']} (N={res['cpg_count']:,})", fontsize=10, fontweight='bold', loc='left')
        ax_left.set_ylabel("Clusters (N)", fontsize=9)
        ax_left.grid(True, linestyle='--', alpha=0.4)

        ax_right.plot(eps_range, res["decay_rate"], linewidth=1.5, color=res["color"])
        ax_right.set_title("Merging Velocity (-dN/dE)", fontsize=10, fontweight='bold', loc='left')
        ax_right.set_ylabel("Merged / 1 bp ΔE", fontsize=9)
        ax_right.grid(True, linestyle='--', alpha=0.4)

    axes[3, 0].set_xlabel("Epsilon (bp)", fontsize=10)
    axes[3, 1].set_xlabel("Epsilon (bp)", fontsize=10)

    plt.tight_layout()
    grid_out = os.path.join(args.output_dir, f"{chrom_name}_cpg_sweep_4way_grid.png")
    plt.savefig(grid_out, dpi=300)
    plt.close()
    print(f"\nGrid Dashboard saved to: {grid_out}")


if __name__ == "__main__":
    main()
