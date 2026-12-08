from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d

def run_cpg_island_overlay(bin_size_bp=200_000):
    script_dir = Path(__file__).parent
    input_dir = (script_dir / "../../Input").resolve()
    output_dir = (script_dir / "../Output").resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    
    cpg_file = output_dir / "chr1_cpg_positions.npy"
    cgi_file = input_dir / "chr1_cpg_islands.tsv"
    
    if not cpg_file.exists():
        raise FileNotFoundError(f"Missing {cpg_file}. Run 01_extract_cpgs.py first.")
    if not cgi_file.exists():
        raise FileNotFoundError(f"Missing {cgi_file}. Run 05_parse_cpg_islands.py first.")

    # 1. Load data
    cpg_positions = np.load(cpg_file)
    cgi_df = pd.read_csv(cgi_file, sep='\t')
    
    n_cpgs = len(cpg_positions)
    max_pos = cpg_positions[-1]
    
    print(f"Loaded {n_cpgs:,} CpG positions and {len(cgi_df):,} official CpG islands.")

    # 2. Binned Velocity Calculation
    bins = np.arange(0, max_pos + bin_size_bp, bin_size_bp)
    cpg_counts, bin_edges = np.histogram(cpg_positions, bins=bins)
    bin_centers_mb = (bin_edges[:-1] + bin_edges[1:]) / 2 / 1e6
    
    velocity_raw = (cpg_counts / bin_size_bp) * 1_000  # CpGs / kb
    velocity_smooth = gaussian_filter1d(velocity_raw, sigma=2.5)
    
    # 3. UCSC CpG Island Density (Islands per Mb)
    cgi_midpoints = cgi_df['midpoint'].values
    cgi_counts, _ = np.histogram(cgi_midpoints, bins=bins)
    cgi_density_per_mb = (cgi_counts / bin_size_bp) * 1_000_000
    cgi_density_smooth = gaussian_filter1d(cgi_density_per_mb, sigma=2.5)

    # 4. Plotting
    fig, (ax_top, ax_mid, ax_bot) = plt.subplots(3, 1, figsize=(15, 11), sharex=True, 
                                                 gridspec_kw={'height_ratios': [1.5, 2.5, 2]})
    
    # --- Panel 1: Decay Curve N(E) ---
    stride = max(1, n_cpgs // 50000)
    ax_top.plot(cpg_positions[::stride] / 1e6, n_cpgs - np.arange(n_cpgs)[::stride], 
                color='#2c3e50', lw=1.5)
    ax_top.set_ylabel('Active Clusters ($N$)', fontsize=11, fontweight='bold')
    ax_top.set_title("Chr1 5' $\\rightarrow$ 3' Sweep Velocity vs. UCSC CpG Island Validation", 
                     fontsize=14, fontweight='bold', pad=12)
    ax_top.grid(True, linestyle='--', alpha=0.4)
    
    # --- Panel 2: Velocity Curve with CpG Island Rug Ticks ---
    ax_mid.plot(bin_centers_mb, velocity_smooth, color='#2980b9', lw=2, label='Sweep Velocity $-\\frac{dN}{dE}$')
    ax_mid.fill_between(bin_centers_mb, 0, velocity_smooth, color='#2980b9', alpha=0.2)
    
    # Add CpG Island midpoints as vertical tick marks along top of plot
    y_rug_pos = np.percentile(velocity_smooth, 99) * 0.92
    ax_mid.scatter(cgi_midpoints / 1e6, np.full_like(cgi_midpoints, y_rug_pos),
                   color='#e74c3c', marker='|', alpha=0.4, s=25, 
                   label=f'UCSC CpG Island Midpoints (n={len(cgi_df):,})')
    
    ax_mid.set_ylabel('Velocity (CpGs/kb)', fontsize=11, fontweight='bold')
    ax_mid.set_ylim(0, np.percentile(velocity_smooth, 99.5) * 1.1)
    ax_mid.grid(True, linestyle='--', alpha=0.4)
    ax_mid.legend(loc='upper right', frameon=True, facecolor='white')
    
    # --- Panel 3: Normalized Comparison (Scale [0, 1]) ---
    v_norm = (velocity_smooth - velocity_smooth.min()) / (velocity_smooth.max() - velocity_smooth.min())
    cgi_norm = (cgi_density_smooth - cgi_density_smooth.min()) / (cgi_density_smooth.max() - cgi_density_smooth.min())
    
    ax_bot.plot(bin_centers_mb, v_norm, color='#2980b9', lw=2, label='Normalized Sweep Velocity')
    ax_bot.plot(bin_centers_mb, cgi_norm, color='#e74c3c', lw=2, linestyle='--', label='Normalized CpG Island Density')
    
    ax_bot.set_xlabel('Genomic Coordinate $E$ (Mb)', fontsize=11, fontweight='bold')
    ax_bot.set_ylabel('Normalized Scale [0, 1]', fontsize=11, fontweight='bold')
    ax_bot.set_xlim(0, max_pos / 1e6)
    ax_bot.set_ylim(-0.05, 1.1)
    ax_bot.grid(True, linestyle='--', alpha=0.4)
    ax_bot.legend(loc='upper right', frameon=True, facecolor='white')
    
    plot_path = output_dir / "chr1_velocity_vs_cpg_islands_validation.png"
    plt.tight_layout()
    plt.savefig(plot_path, dpi=300)
    plt.close()
    
    # Calculate Correlation
    corr = np.corrcoef(velocity_smooth, cgi_density_smooth)[0, 1]
    print(f"Validation plot saved to: {plot_path.resolve()}")
    print(f"Pearson Correlation between Sweep Velocity and CpG Island Density: r = {corr:.4f}")

if __name__ == "__main__":
    run_cpg_island_overlay()
