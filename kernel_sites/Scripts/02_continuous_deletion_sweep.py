from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def run_continuous_deletion_sweep():
    script_dir = Path(__file__).parent
    input_file = script_dir / "../Output/chr1_cpg_positions.npy"
    output_dir = script_dir / "../Output"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if not input_file.exists():
        raise FileNotFoundError(f"Missing {input_file}. Run 01_extract_cpgs.py first.")

    positions = np.load(input_file)
    n_cpgs = len(positions)
    print(f"Loaded {n_cpgs:,} CpG sites across Chromosome 1.")

    # CpG index i corresponds to the i-th CpG absorbed into Cluster 1
    # Remaining clusters Y = Total CpGs - i
    cpg_indices = np.arange(n_cpgs)
    remaining_clusters = n_cpgs - cpg_indices
    
    # Distance of each CpG from chromosome start (0 bp)
    genomic_distance_bp = positions

    # Log exact deletion coordinates
    df_deletions = pd.DataFrame({
        'chrom': 'chr1',
        'cpg_index': cpg_indices + 1,
        'exact_deletion_coordinate': positions,
        'remaining_clusters': remaining_clusters
    })
    
    tsv_out = output_dir / "chr1_continuous_sweep_deletions.tsv"
    df_deletions.to_csv(tsv_out, sep='\t', index=False)
    print(f"Logged all {n_cpgs:,} deletion coordinates to: {tsv_out.resolve()}")

    # Plotting: X = Genomic Distance across entire Chromosome 1, Y = Remaining Clusters
    plt.figure(figsize=(12, 6))
    
    # Downsample points for rendering efficiency (~50k display points)
    stride = max(1, n_cpgs // 50000)
    
    plt.plot(
        genomic_distance_bp[::stride] / 1e6,  # Convert bp to Megabases (Mb)
        remaining_clusters[::stride],
        color='#1f77b4',
        linewidth=1.5,
        label='Continuous 5\' $\\rightarrow$ 3\' Wavefront'
    )
    
    plt.title("Continuous CpG Cluster Deletion Sweep Across Chr1", fontsize=14, fontweight='bold')
    plt.xlabel('Distance along Chromosome 1 (Mb)', fontsize=12)
    plt.ylabel('Total Clusters Remaining', fontsize=12)
    plt.xlim(0, max(positions) / 1e6)
    plt.ylim(0, n_cpgs * 1.02)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend(fontsize=11)
    
    plot_path = output_dir / "chr1_continuous_deletion_sweep.png"
    plt.tight_layout()
    plt.savefig(plot_path, dpi=300)
    plt.close()
    
    print(f"Plot saved to: {plot_path.resolve()}")
    print(f"Start: {n_cpgs:,} clusters at X = {positions[0]:,} bp")
    print(f"End: 1 cluster remaining at X = {positions[-1]:,} bp")

if __name__ == "__main__":
    run_continuous_deletion_sweep()
