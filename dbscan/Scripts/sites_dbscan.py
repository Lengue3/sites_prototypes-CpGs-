#!/usr/bin/env python3
import os
import sys
import re
import gzip
import argparse
import numpy as np
import matplotlib.pyplot as plt

# Path resolution: 
# SCRIPT_DIR   = <project_root>/dbscan/Scripts
# DBSCAN_DIR   = <project_root>/dbscan
# PROJECT_ROOT = <project_root>
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DBSCAN_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
PROJECT_ROOT = os.path.abspath(os.path.join(DBSCAN_DIR, ".."))

DEFAULT_INPUT_DIR = os.path.join(PROJECT_ROOT, "Input")
DEFAULT_OUTPUT_DIR = os.path.join(DBSCAN_DIR, "Results", "Cluster_Decay")


def load_bed_intervals(bed_path, target_chrom=None, pad_bp=0):
    """
    Parses a BED file (.bed or .bed.gz) and returns list of (start, end) tuples for target_chrom.
    Optionally expands each interval by pad_bp on both sides (e.g., 2000 bp for CpG Shores, 4000 bp for Shelves).
    """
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
    """
    Merges overlapping or contiguous [start, end) genomic intervals into a sorted numpy array.
    """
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
    """
    Filters out CpG positions that fall inside any [start, end) interval in merged_intervals.
    Returns (unmasked_positions, is_masked_boolean_array).
    """
    if len(positions) == 0 or len(merged_intervals) == 0:
        return positions, np.zeros(len(positions), dtype=bool)

    starts = merged_intervals[:, 0]
    ends = merged_intervals[:, 1]

    idx = np.searchsorted(starts, positions, side='right') - 1
    is_masked = (idx >= 0) & (positions < ends[idx])

    return positions[~is_masked], is_masked


def extract_cpg_positions(fasta_path, mask_softmasked=False):
    """
    Parses single chromosome FASTA and returns chromosome name and 0-based CpG positions.
    If mask_softmasked=True, ignores lowercase CpG sequences (soft-masked FASTA repeats).
    """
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

    if mask_softmasked:
        print("  - Scanning for strictly uppercase CpG (CG) dinucleotides (soft-masked FASTA repeats excluded)...")
        cpg_positions = np.array([m.start() for m in re.finditer(r'CG', full_seq_raw)], dtype=np.int64)
    else:
        print("  - Scanning for CpG (CG) dinucleotides...")
        full_seq = full_seq_raw.upper()
        cpg_positions = np.array([m.start() for m in re.finditer(r'CG', full_seq)], dtype=np.int64)

    print(f"  - Found {len(cpg_positions):,} initial CpG sites.")
    return chrom_name, cpg_positions


def run_sweep_and_plot(cpg_positions, chrom_name, output_dir, max_eps=200, step_eps=1, min_pts=1, is_masked=False, suffix_tag=""):
    if len(cpg_positions) == 0:
        print("Error: No CpG sites remaining after filtering.")
        return

    pos = np.sort(cpg_positions)
    eps_range = np.arange(step_eps, max_eps + step_eps, step_eps)

    print(f"  - Running DBSCAN sweep over epsilon {step_eps} to {max_eps:,} bp (step: {step_eps} bp, min_pts: {min_pts})...")

    # 1. Compute 1D DBSCAN cluster count for each epsilon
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

    # 2. Merging Velocity (-dN/dE in bp units)
    decay_rate = -np.gradient(counts, eps_range)
    decay_rate = np.clip(decay_rate, a_min=0, a_max=None)

    # 3. Labeling and Filename Formatting
    plot_color = '#d97706' if (is_masked or suffix_tag) else '#2563eb'
    if suffix_tag:
        status_label = f" ({suffix_tag})"
        suffix = f"_{suffix_tag.lstrip('_')}"
    elif is_masked:
        status_label = " (Masked)"
        suffix = "_masked"
    else:
        status_label = ""
        suffix = ""

    # 4. Generate 2-Panel Linear Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Left Panel: Cluster Count Decay vs Epsilon
    ax1.plot(eps_range, counts, linewidth=1.5, color=plot_color)
    ax1.set_title(f"CpG Cluster Count Decay: {chrom_name}{status_label} (min_pts={min_pts})", fontsize=10, fontweight='bold')
    ax1.set_xlabel("Epsilon (bp)", fontsize=10)
    ax1.set_ylabel("Total Number of Clusters (N)", fontsize=10)
    ax1.grid(True, linestyle='--', alpha=0.5)

    # Right Panel: Merging Velocity (-dN/dE)
    ax2.plot(eps_range, decay_rate, linewidth=1.5, color=plot_color)
    ax2.set_title(f"Merging Velocity: {chrom_name}{status_label} (min_pts={min_pts})", fontsize=10, fontweight='bold')
    ax2.set_xlabel("Epsilon (bp)", fontsize=10)
    ax2.set_ylabel(f"Clusters Merged / {step_eps} bp ΔEpsilon", fontsize=10)

    max_decay = np.max(decay_rate) if len(decay_rate) > 0 else 1.0
    ax2.set_ylim(bottom=0, top=max(max_decay * 1.05, 1.0))
    ax2.grid(True, linestyle='--', alpha=0.5)

    plt.suptitle(f"Individual CpG Dynamics ({step_eps}–{max_eps} bp, min_pts={min_pts}): {chrom_name}{status_label}", fontsize=12, y=0.98)
    plt.tight_layout()

    os.makedirs(output_dir, exist_ok=True)
    out_png = os.path.join(output_dir, f"{chrom_name}_cpg_sweep_minpts{min_pts}{suffix}.png")
    plt.savefig(out_png, dpi=300)
    plt.close()
    print(f"Plot successfully saved to: {out_png}")


def main():
    parser = argparse.ArgumentParser(description="1D CpG distance sweep with linear scale and region masking support.")
    parser.add_argument("-i", "--fasta", help="Input FASTA file path (default: searches Input/ folder)")
    parser.add_argument("-o", "--output_dir", default=DEFAULT_OUTPUT_DIR, help="Directory to save output plot (default: Results/Cluster_Decay)")
    parser.add_argument("--max_eps", type=int, default=200, help="Maximum epsilon in bp (default: 200)")
    parser.add_argument("--step_eps", type=int, default=1, help="Epsilon step size in bp (default: 1)")
    parser.add_argument("--min_pts", type=int, default=1, help="Minimum points required to form a DBSCAN core cluster (default: 1)")
    
    # Masking Options
    parser.add_argument("--cpgi", help="Path to CpG islands BED file (e.g., Human_annotations/cpgIslands_chr1_hg38.bed)")
    parser.add_argument("--pad_cpgi", type=int, default=0, help="Expand CpG island boundaries by N bp on both sides (e.g. 2000 for Shores, 4000 for Shelves)")
    parser.add_argument("--repeats", help="Path to repeat sequences BED file (e.g., Human_annotations/repeats_chr1_hg38.bed)")
    parser.add_argument("--mask_bed", action="append", default=[], help="Additional BED file(s) containing regions to mask out")
    parser.add_argument("--mask_softmasked", action="store_true", help="Exclude soft-masked (lowercase) repeats present directly in FASTA")
    
    # Naming Option
    parser.add_argument("--suffix", type=str, default="", help="Custom suffix tag for output plot filename and titles")

    args = parser.parse_args()

    # 1. Resolve FASTA Path
    if args.fasta:
        fasta_path = os.path.abspath(args.fasta)
    else:
        input_files = [f for f in os.listdir(DEFAULT_INPUT_DIR) if f.endswith(('.fa', '.fasta'))] if os.path.exists(DEFAULT_INPUT_DIR) else []
        if not input_files:
            print(f"Error: No .fa/.fasta file found in {DEFAULT_INPUT_DIR}.")
            sys.exit(1)
        fasta_path = os.path.join(DEFAULT_INPUT_DIR, input_files[0])

    # 2. Extract CpG positions
    chrom_name, cpg_positions = extract_cpg_positions(fasta_path, mask_softmasked=args.mask_softmasked)

    # 3. Collect BED mask regions
    all_intervals = []

    if args.cpgi:
        print(f"  - Loading CpG Islands from BED: {args.cpgi} (Padding: +-{args.pad_cpgi} bp)")
        cpg_intervals = load_bed_intervals(args.cpgi, target_chrom=chrom_name, pad_bp=args.pad_cpgi)
        print(f"    Loaded {len(cpg_intervals):,} CpG Island intervals matching {chrom_name}.")
        all_intervals.extend(cpg_intervals)

    if args.repeats:
        print(f"  - Loading Repeats from BED: {args.repeats}")
        repeat_intervals = load_bed_intervals(args.repeats, target_chrom=chrom_name, pad_bp=0)
        print(f"    Loaded {len(repeat_intervals):,} Repeat intervals matching {chrom_name}.")
        all_intervals.extend(repeat_intervals)

    for bed_file in args.mask_bed:
        print(f"  - Loading custom mask intervals from BED: {bed_file}")
        custom_intervals = load_bed_intervals(bed_file, target_chrom=chrom_name, pad_bp=0)
        print(f"    Loaded {len(custom_intervals):,} intervals matching {chrom_name}.")
        all_intervals.extend(custom_intervals)

    # 4. Filter CpG positions
    is_masked = False
    if all_intervals:
        print("  - Merging genomic mask intervals...")
        merged_mask = merge_intervals(all_intervals)
        
        print("  - Filtering CpG sites falling within masked regions...")
        initial_count = len(cpg_positions)
        cpg_positions, masked_bool = mask_positions(cpg_positions, merged_mask)
        num_removed = np.sum(masked_bool)
        
        if initial_count > 0:
            print(f"  - Excluded {num_removed:,} CpG sites ({num_removed / initial_count * 100:.2f}%).")
        print(f"  - Remaining CpG sites for DBSCAN: {len(cpg_positions):,}")
        is_masked = True
    elif args.mask_softmasked:
        is_masked = True

    # 5. Run DBSCAN sweep and plot
    run_sweep_and_plot(
        cpg_positions, 
        chrom_name, 
        args.output_dir, 
        max_eps=args.max_eps, 
        step_eps=args.step_eps, 
        min_pts=args.min_pts,
        is_masked=is_masked,
        suffix_tag=args.suffix
    )


if __name__ == "__main__":
    main()