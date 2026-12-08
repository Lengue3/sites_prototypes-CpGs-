from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

def run_sweep_and_velocity(window_size_bp=500_000):
    script_dir = Path(__file__).parent
    input_file = script_dir / "../Output/chr1_cpg_positions.npy"
    output_dir = script_dir / "../Output"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if not input_file.exists():
        raise FileNotFoundError(f"Missing {input_file}. Run 01_extract_cpgs.py first.")

    positions = np.load(input_file)
    n_cpgs = len(positions)
    max_pos = positions[-1]
    print(f"Loaded {n_cpgs:,} CpG sites across Chromosome 1 ({max_pos:,} bp).")

    # --- Top Panel Data: Total Active Clusters N vs Distance E ---
    cpg_indices = np.arange(n_cpgs)
    remaining_clusters = n_cpgs - cpg_indices
    
    # Downsample top curve for plotting efficiency
    stride = max(1, n_cpgs // 50000)
    pos_mb_top = positions[::stride] / 1e6
    clusters_top = remaining_clusters[::stride]

    # --- Bottom Panel Data: Merging Velocity -dN/dE ---
    # Bin genomic distance into fixed windows (e.g. 500 kb)
    bins = np.arange(0, max_pos + window_size_bp, window_size_bp)
    counts, bin_edges = np.histogram(positions, bins=bins)
    
    # Bin centers in Megabases
    bin_centers_mb = (bin_edges[:-1] + bin_edges[1:]) / 2 / 1e6
    
    # Velocity -dN/dE expressed as merged CpGs per kilobase (CpGs/kb)
    velocity_cpg_per_kb = (counts / window_size_bp) * 1_000

    # --- Plotting Stacked Subplots ---
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 9), sharex=True)
    
    # Panel 1: Remaining Clusters N(E)
    ax1.plot(pos_mb_top, clusters_top, color='#1f77b4', linewidth=1.5)
    ax1.set_ylabel('Active Clusters ($N$)', fontsize=12, fontweight='bold')
    ax1.set_title("Chr1 5' $\\rightarrow$ 3' Sweep: Cluster Decay & Merging Velocity", fontsize=14, fontweight='bold')
    ax1.grid(True, linestyle='--', alpha=0.5)
    ax1.set_ylim(0, n_cpgs * 1.02)
    
    # Panel 2: Merging Velocity -dN/dE
    ax2.plot(bin_centers_mb, velocity_cpg_per_kb, color='#d62728', linewidth=1.2)
    ax2.fill_between(bin_centers_mb, 0, velocity_cpg_per_kb, color='#d62728', alpha=0.2)
    ax2.set_xlabel('Genomic Coordinate $E$ (Mb)', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Merging Velocity $-\\frac{dN}{dE}$ (CpGs/kb)', fontsize=12, fontweight='bold')
    ax2.grid(True, linestyle='--', alpha=0.5)
    ax2.set_xlim(0, max_pos / 1e6)
    ax2.set_ylim(bottom=0)

    plot_path = output_dir / "chr1_sweep_and_merging_velocity.png"
    plt.tight_layout()
    plt.savefig(plot_path, dpi=300)
    plt.close()
    
    print(f"Dual-panel plot saved to: {plot_path.resolve()}")

if __name__ == "__main__":
    run_sweep_and_velocity(window_size_bp=500_000)
