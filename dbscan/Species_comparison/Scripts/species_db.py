#!/usr/bin/env python3
import os
import sys
import re
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
import concurrent.futures


def parse_fasta_chromosomes(fasta_path):
    """
    Yields (chrom_name, cpg_positions, chrom_len) for each record in single/multi-FASTA files.
    """
    print(f"Reading FASTA file: {fasta_path}")
    current_chrom = None
    chunks = []

    with open(fasta_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith('>'):
                if current_chrom is not None:
                    full_seq = "".join(chunks).upper()
                    cpgs = np.array([m.start() for m in re.finditer(r'CG', full_seq)], dtype=np.int64)
                    yield current_chrom, cpgs, len(full_seq)
                    chunks = []
                current_chrom = line[1:].split()[0]
            else:
                chunks.append(line)

    if current_chrom is not None:
        full_seq = "".join(chunks).upper()
        cpgs = np.array([m.start() for m in re.finditer(r'CG', full_seq)], dtype=np.int64)
        yield current_chrom, cpgs, len(full_seq)


def run_sweep_and_plot(cpg_positions, chrom_len, chrom_name, output_dir, species_label, min_eps=100, max_eps=200000, step_eps=100, min_pts=1):
    if len(cpg_positions) == 0:
        print(f"Skipping {chrom_name}: No CpG sites found.")
        return None

    pos = np.sort(cpg_positions)
    total_cpgs = len(pos)

    # Linear epsilon sampling in 100 bp steps
    eps_range = np.arange(min_eps, max_eps + 1, step_eps, dtype=np.int64)

    # Fast vectorized calculation for min_pts = 1 (connected components)
    if min_pts == 1:
        if total_cpgs > 1:
            gaps_sorted = np.sort(np.diff(pos))
            n_merges = np.searchsorted(gaps_sorted, eps_range, side='right')
            counts = total_cpgs - n_merges
        else:
            counts = np.ones(len(eps_range), dtype=np.int64)
    else:
        # Core-point sweep for min_pts > 1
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

    eps_kb = eps_range / 1000.0

    # Merging velocity (-dN/dE) per 1 kb change in epsilon
    decay_rate = -np.gradient(counts, eps_kb)
    decay_rate = np.clip(decay_rate, a_min=0, a_max=None)

    # Plot generation
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    plot_color = '#2563eb'
    formatter = ScalarFormatter()
    formatter.set_scientific(False)

    # Left Panel: Cluster Count Decay (Log x-axis)
    ax1.plot(eps_kb, counts, linewidth=1.5, color=plot_color)
    ax1.set_title(f"CpG Cluster Decay: {chrom_name} ({species_label}, min_pts={min_pts})", fontsize=11, fontweight='bold')
    ax1.set_xlabel("Epsilon (kb) [Log Scale]", fontsize=10)
    ax1.set_ylabel("Total Number of Clusters (N)", fontsize=10)
    ax1.set_xscale('log')
    ax1.xaxis.set_major_formatter(formatter)
    ax1.grid(True, linestyle='--', alpha=0.5, which='both')

    # Right Panel: Merging Velocity (Log x-axis)
    ax2.plot(eps_kb, decay_rate, linewidth=1.5, color=plot_color)
    ax2.set_title(f"Merging Velocity (-dN/dE): {chrom_name} (100 bp steps)", fontsize=11, fontweight='bold')
    ax2.set_xlabel("Epsilon (kb) [Log Scale]", fontsize=10)
    ax2.set_ylabel("Clusters Merged / 1 kb ΔEpsilon", fontsize=10)
    ax2.set_xscale('log')
    ax2.xaxis.set_major_formatter(formatter)
    ax2.grid(True, linestyle='--', alpha=0.5, which='both')

    plt.suptitle(f"CpG Dynamics ({species_label} - {chrom_name}): {total_cpgs:,} CpGs, {chrom_len/1e6:.1f} Mb", fontsize=13, y=0.98)
    plt.tight_layout()

    os.makedirs(output_dir, exist_ok=True)
    out_png = os.path.join(output_dir, f"{species_label}_{chrom_name}_cpg_sweep_minpts{min_pts}.png")
    plt.savefig(out_png, dpi=300)
    plt.close()

    # Create dataframe for summary output
    df_metrics = pd.DataFrame({
        'species': species_label,
        'chromosome': chrom_name,
        'eps_bp': eps_range,
        'eps_kb': eps_kb,
        'n_clusters': counts,
        'decay_rate': decay_rate
    })
    
    return df_metrics


def main():
    parser = argparse.ArgumentParser(description="Per-chromosome 1D CpG DBSCAN sweep for spatial dynamics.")
    parser.add_argument("-i", "--fasta", required=True, help="Input chromosome FASTA file path")
    parser.add_argument("-s", "--species", default="Human", help="Species label (e.g. Human, Mouse, Macaque)")
    parser.add_argument("-o", "--output_dir", default="Results", help="Directory to save output plots and CSVs")
    parser.add_argument("-t", "--threads", type=int, default=4, help="Number of parallel worker processes (default: 4)")
    parser.add_argument("--min_eps", type=int, default=100, help="Minimum epsilon in bp (default: 100)")
    parser.add_argument("--max_eps", type=int, default=200000, help="Maximum epsilon in bp (default: 200000)")
    parser.add_argument("--step_eps", type=int, default=100, help="Epsilon step size in bp (default: 100)")
    parser.add_argument("--min_pts", type=int, default=1, help="DBSCAN min_pts parameter (default: 1)")

    args = parser.parse_args()

    valid_chroms = set([str(i) for i in range(1, 23)] + ["X", "Y", "chrX", "chrY"] + [f"chr{i}" for i in range(1, 23)])

    # Pre-parse FASTA records
    chrom_tasks = []
    for chrom_name, cpg_positions, chrom_len in parse_fasta_chromosomes(args.fasta):
        if chrom_name not in valid_chroms:
            continue
        chrom_tasks.append((chrom_name, cpg_positions, chrom_len))

    print(f"Starting parallel processing for {args.species} across {len(chrom_tasks)} chromosomes using {args.threads} CPU cores...")

    all_summaries = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.threads) as executor:
        future_to_chrom = {
            executor.submit(
                run_sweep_and_plot,
                cpgs,
                length,
                name,
                args.output_dir,
                args.species,
                args.min_eps,
                args.max_eps,
                args.step_eps,
                args.min_pts
            ): name for name, cpgs, length in chrom_tasks
        }

        for future in concurrent.futures.as_completed(future_to_chrom):
            chrom_name = future_to_chrom[future]
            try:
                df_chrom = future.result()
                if df_chrom is not None:
                    all_summaries.append(df_chrom)
                print(f"✓ Finished {args.species} {chrom_name}")
            except Exception as exc:
                print(f"✗ Chromosome {chrom_name} generated an exception: {exc}")

    if all_summaries:
        combined_df = pd.concat(all_summaries, ignore_index=True)
        csv_path = os.path.join(args.output_dir, f"{args.species}_all_chromosomes_sweep.csv")
        combined_df.to_csv(csv_path, index=False)
        print(f"Saved combined species metrics table to: {csv_path}")


if __name__ == "__main__":
    main()
