#!/usr/bin/env python3
import os
import sys
import re
import gc
import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DBSCAN_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
PROJECT_ROOT = os.path.abspath(os.path.join(DBSCAN_DIR, ".."))

DEFAULT_INPUT_DIR = os.path.join(PROJECT_ROOT, "Input")
DEFAULT_OUTPUT_DIR = os.path.join(DBSCAN_DIR, "Results")


def extract_cpg_positions(fasta_path):
    """Parses FASTA and returns 0-based CpG positions in int32 to conserve RAM."""
    print(f"Reading FASTA file: {fasta_path}")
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

    full_seq = "".join(sequence_chunks).upper()
    print(f"  - Loaded sequence for '{chrom_name}' ({len(full_seq):,} bp)")

    print("  - Scanning for CpG (CG) dinucleotides...")
    cpg_positions = np.array([m.start() for m in re.finditer(r'CG', full_seq)], dtype=np.int32)
    print(f"  - Found {len(cpg_positions):,} individual CpG sites.")

    # Free sequence memory immediately
    del full_seq
    del sequence_chunks
    gc.collect()

    return chrom_name, cpg_positions


def run_master_sweep(cpg_positions, max_eps=100000, step_eps=100, min_pts_range=range(1, 10)):
    """Computes cluster count curves for min_pts 1..10 in a low-memory single pass."""
    pos = np.sort(cpg_positions)
    eps_range = np.arange(step_eps, max_eps + step_eps, step_eps, dtype=np.int32)
    min_pts_list = list(min_pts_range)
    
    # Store results in a small 2D matrix: shape (len(min_pts), len(eps_range))
    counts_matrix = np.zeros((len(min_pts_list), len(eps_range)), dtype=np.int32)

    print(f"  - Executing unified DBSCAN sweep (Eps: 100–{max_eps:,} bp, MinPts: 1–10)...")

    for e_idx, eps in enumerate(eps_range):
        # Calculate neighbors once per epsilon (independent of min_pts)
        left = np.searchsorted(pos, pos - eps, side='left')
        right = np.searchsorted(pos, pos + eps, side='right')
        n_neighbors = (right - left).astype(np.int32)

        # Evaluate across all min_pts values
        for m_idx, min_pts in enumerate(min_pts_list):
            if min_pts == 1:
                # Every point is a core point when min_pts = 1
                core_gaps = np.diff(pos)
                counts_matrix[m_idx, e_idx] = len(pos) - np.sum(core_gaps <= eps)
            else:
                is_core = n_neighbors >= min_pts
                core_pos = pos[is_core]
                n_core = len(core_pos)

                if n_core == 0:
                    counts_matrix[m_idx, e_idx] = 0
                else:
                    core_gaps = np.diff(core_pos)
                    counts_matrix[m_idx, e_idx] = n_core - np.sum(core_gaps <= eps)

    return eps_range, min_pts_list, counts_matrix


def generate_plots_and_dashboard(chrom_name, eps_range, min_pts_list, counts_matrix, output_dir):
    """Generates comparison figures and an HTML dashboard."""
    os.makedirs(output_dir, exist_ok=True)
    eps_kb = eps_range / 1000.0
    formatter = ScalarFormatter()
    formatter.set_scientific(False)

    # Compute Merging Velocities (-dN/dE) for all runs
    velocity_matrix = np.zeros((len(min_pts_list), len(eps_range)), dtype=np.float32)
    summary_metrics = []

    for idx, min_pts in enumerate(min_pts_list):
        counts = counts_matrix[idx]
        decay_rate = -np.gradient(counts, eps_kb)
        decay_rate = np.clip(decay_rate, a_min=0, a_max=None)
        velocity_matrix[idx] = decay_rate

        max_clusters = int(np.max(counts))
        max_vel_idx = np.argmax(decay_rate)
        peak_vel = float(decay_rate[max_vel_idx])
        peak_eps_kb = float(eps_kb[max_vel_idx])

        summary_metrics.append({
            'min_pts': min_pts,
            'max_clusters': max_clusters,
            'peak_vel': peak_vel,
            'peak_eps_kb': peak_eps_kb,
            'clusters_10kb': int(counts[np.searchsorted(eps_range, 10000)]),
            'clusters_100kb': int(counts[-1])
        })

    # 1. Summary Dual-Panel Overlay Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    colors = plt.cm.turbo(np.linspace(0, 1, len(min_pts_list)))

    for idx, min_pts in enumerate(min_pts_list):
        counts = counts_matrix[idx]
        decay_rate = velocity_matrix[idx]

        ax1.plot(eps_kb, counts, linewidth=1.8, label=f"min_pts={min_pts}", color=colors[idx])
        ax2.plot(eps_kb, decay_rate, linewidth=1.8, label=f"min_pts={min_pts}", color=colors[idx])

    ax1.set_title(f"Cluster Decay Overlay: {chrom_name}", fontsize=12, fontweight='bold')
    ax1.set_xlabel("Epsilon (kb) [Log Scale]", fontsize=10)
    ax1.set_ylabel("Total Clusters (N)", fontsize=10)
    ax1.set_xscale('log')
    ax1.xaxis.set_major_formatter(formatter)
    ax1.grid(True, linestyle='--', alpha=0.5, which='both')
    ax1.legend(fontsize=8, loc='upper right')

    ax2.set_title(f"Merging Velocity (-dN/dE) Overlay: {chrom_name}", fontsize=12, fontweight='bold')
    ax2.set_xlabel("Epsilon (kb) [Log Scale]", fontsize=10)
    ax2.set_ylabel("Clusters Merged / 1 kb ΔEpsilon", fontsize=10)
    ax2.set_xscale('log')
    ax2.xaxis.set_major_formatter(formatter)
    ax2.grid(True, linestyle='--', alpha=0.5, which='both')
    ax2.legend(fontsize=8, loc='upper right')

    plt.suptitle(f"DBSCAN Parameter Sensitivity Analysis (min_pts 1–10): {chrom_name}", fontsize=14, y=0.98)
    plt.tight_layout()

    overlay_png = os.path.join(output_dir, f"{chrom_name}_overlay_minpts_1_10.png")
    plt.savefig(overlay_png, dpi=200)
    plt.close()

    # 2. SEPARATE SECTION 1: Cluster Count Decay (2x5 Grid)
    fig, axes = plt.subplots(2, 5, figsize=(20, 7), sharex=True)
    axes = axes.flatten()

    for idx, min_pts in enumerate(min_pts_list):
        ax = axes[idx]
        counts = counts_matrix[idx]
        ax.plot(eps_kb, counts, color='#2563eb', linewidth=1.5)
        ax.set_title(f"min_pts = {min_pts}", fontsize=10, fontweight='bold')
        ax.set_xscale('log')
        ax.xaxis.set_major_formatter(formatter)
        ax.grid(True, linestyle='--', alpha=0.4)
        if idx % 5 == 0:
            ax.set_ylabel("Clusters (N)", fontsize=9)
        if idx >= 5:
            ax.set_xlabel("Epsilon (kb)", fontsize=9)

    plt.suptitle(f"Individual Cluster Decay Curves (N) by min_pts: {chrom_name}", fontsize=13)
    plt.tight_layout()

    decay_grid_png = os.path.join(output_dir, f"{chrom_name}_decay_grid_minpts_1_10.png")
    plt.savefig(decay_grid_png, dpi=200)
    plt.close()

    # 3. SEPARATE SECTION 2: Merging Velocity -dN/dE (2x5 Grid)
    fig, axes = plt.subplots(2, 5, figsize=(20, 7), sharex=True)
    axes = axes.flatten()

    for idx, min_pts in enumerate(min_pts_list):
        ax = axes[idx]
        decay_rate = velocity_matrix[idx]
        ax.plot(eps_kb, decay_rate, color='#dc2626', linewidth=1.5)
        ax.set_title(f"min_pts = {min_pts}", fontsize=10, fontweight='bold')
        ax.set_xscale('log')
        ax.xaxis.set_major_formatter(formatter)
        ax.set_ylim(bottom=0)
        ax.grid(True, linestyle='--', alpha=0.4)
        if idx % 5 == 0:
            ax.set_ylabel("Merged / 1 kb ΔE", fontsize=9)
        if idx >= 5:
            ax.set_xlabel("Epsilon (kb)", fontsize=9)

    plt.suptitle(f"Individual Merging Velocity Curves (-dN/dE) by min_pts: {chrom_name}", fontsize=13)
    plt.tight_layout()

    velocity_grid_png = os.path.join(output_dir, f"{chrom_name}_velocity_grid_minpts_1_10.png")
    plt.savefig(velocity_grid_png, dpi=200)
    plt.close()

    # 4. Generate HTML Dashboard
    html_path = os.path.join(output_dir, f"{chrom_name}_dbscan_dashboard.html")
    
    table_rows = "".join([
        f"<tr><td><b>{m['min_pts']}</b></td>"
        f"<td>{m['max_clusters']:,}</td>"
        f"<td>{m['peak_vel']:.1f}</td>"
        f"<td>{m['peak_eps_kb']:.1f} kb</td>"
        f"<td>{m['clusters_10kb']:,}</td>"
        f"<td>{m['clusters_100kb']:,}</td></tr>"
        for m in summary_metrics
    ])

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>DBSCAN CpG Dashboard - {chrom_name}</title>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; margin: 20px; background-color: #f8fafc; color: #0f172a; }}
        h1 {{ color: #1e293b; border-bottom: 2px solid #e2e8f0; padding-bottom: 10px; }}
        .container {{ max-width: 1400px; margin: 0 auto; }}
        .card {{ background: white; padding: 20px; border-radius: 8px; box-shadow: 0 1px 3px rgba(0,0,0,0.1); margin-bottom: 25px; }}
        img {{ max-width: 100%; height: auto; border-radius: 4px; }}
        table {{ width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 14px; }}
        th, td {{ padding: 10px 12px; text-align: left; border-bottom: 1px solid #e2e8f0; }}
        th {{ background-color: #f1f5f9; font-weight: 600; color: #334155; }}
        tr:hover {{ background-color: #f8fafc; }}
        .badge-blue {{ background-color: #dbeafe; color: #1e40af; padding: 3px 8px; border-radius: 4px; font-weight: 600; font-size: 13px; }}
        .badge-red {{ background-color: #fee2e2; color: #991b1b; padding: 3px 8px; border-radius: 4px; font-weight: 600; font-size: 13px; }}
    </style>
</head>
<body>
    <div class="container">
        <h1>DBSCAN CpG Parameter Comparison: {chrom_name}</h1>
        
        <div class="card">
            <h2>Summary Comparison Table (min_pts 1–10)</h2>
            <table>
                <thead>
                    <tr>
                        <th>min_pts</th>
                        <th>Max Cluster Count</th>
                        <th>Peak Merging Velocity</th>
                        <th>Epsilon at Peak Velocity</th>
                        <th>Clusters at 10 kb</th>
                        <th>Clusters at 100 kb</th>
                    </tr>
                </thead>
                <tbody>
                    {table_rows}
                </tbody>
            </table>
        </div>

        <div class="card">
            <h2>Summary Overlay Analysis (0.1 kb – 100 kb)</h2>
            <img src="{os.path.basename(overlay_png)}" alt="Overlay Comparison Plot">
        </div>

        <div class="card">
            <h2>Section 1: Individual Cluster Decay Curves (N) <span class="badge-blue">min_pts 1–10</span></h2>
            <img src="{os.path.basename(decay_grid_png)}" alt="Cluster Decay Grid Matrix">
        </div>

        <div class="card">
            <h2>Section 2: Individual Merging Velocity Curves (-dN/dE) <span class="badge-red">min_pts 1–10</span></h2>
            <img src="{os.path.basename(velocity_grid_png)}" alt="Merging Velocity Grid Matrix">
        </div>
    </div>
</body>
</html>
"""
    with open(html_path, 'w') as f:
        f.write(html_content)

    print(f"\nExecution Complete!")
    print(f"  - Overlay Plot saved: {overlay_png}")
    print(f"  - Cluster Decay Grid saved: {decay_grid_png}")
    print(f"  - Merging Velocity Grid saved: {velocity_grid_png}")
    print(f"  - HTML Dashboard saved: {html_path}")


def main():
    parser = argparse.ArgumentParser(description="Master Low-RAM 1D DBSCAN Parameter Sweep Dashboard.")
    parser.add_argument("-i", "--fasta", help="Input FASTA file path")
    parser.add_argument("-o", "--output_dir", default=DEFAULT_OUTPUT_DIR, help="Output directory")

    args = parser.parse_args()

    if args.fasta:
        fasta_path = os.path.abspath(args.fasta)
    else:
        input_files = [f for f in os.listdir(DEFAULT_INPUT_DIR) if f.endswith(('.fa', '.fasta'))] if os.path.exists(DEFAULT_INPUT_DIR) else []
        if not input_files:
            print(f"Error: No .fa/.fasta file found in {DEFAULT_INPUT_DIR}.")
            sys.exit(1)
        fasta_path = os.path.join(DEFAULT_INPUT_DIR, input_files[0])

    chrom_name, cpg_positions = extract_cpg_positions(fasta_path)
    eps_range, min_pts_list, counts_matrix = run_master_sweep(
        cpg_positions, max_eps=100000, step_eps=100, min_pts_range=range(1, 10)
    )
    generate_plots_and_dashboard(chrom_name, eps_range, min_pts_list, counts_matrix, args.output_dir)


if __name__ == "__main__":
    main()
