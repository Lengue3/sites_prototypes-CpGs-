from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d

def plot_enhanced_velocity(bin_size_bp=100_000):
    script_dir = Path(__file__).parent
    input_file = script_dir / "../Output/chr1_cpg_positions.npy"
    output_dir = script_dir / "../Output"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    positions = np.load(input_file)
    n_cpgs = len(positions)
    max_pos = positions[-1]
    
    # 1. High-resolution raw binned density (100 kb bins)
    bins = np.arange(0, max_pos + bin_size_bp, bin_size_bp)
    counts, bin_edges = np.histogram(positions, bins=bins)
    bin_centers_mb = (bin_edges[:-1] + bin_edges[1:]) / 2 / 1e6
    raw_velocity = (counts / bin_size_bp) * 1_000  # CpGs / kb
    
    # 2. Multi-scale Gaussian smoothing
    # Fine scale (~300 kb bandwidth) and Macro scale (~2 Mb bandwidth)
    velocity_fine = gaussian_filter1d(raw_velocity, sigma=3)
    velocity_macro = gaussian_filter1d(raw_velocity, sigma=20)
    
    mean_velocity = np.mean(raw_velocity[raw_velocity > 0])
    
    # --- Plotting Setup ---
    fig = plt.figure(figsize=(15, 10))
    gs = fig.add_gridspec(3, 1, height_ratios=[2, 2.5, 0.4], hspace=0.15)
    
    ax_top = fig.add_subplot(gs[0])
    ax_mid = fig.add_subplot(gs[1], sharex=ax_top)
    ax_heat = fig.add_subplot(gs[2], sharex=ax_top)
    
    # --- Top Panel: Decay Curve N(E) ---
    stride = max(1, n_cpgs // 50000)
    ax_top.plot(positions[::stride] / 1e6, n_cpgs - np.arange(n_cpgs)[::stride], color='#2c3e50', lw=1.5)
    ax_top.set_ylabel('Active Clusters ($N$)', fontsize=11, fontweight='bold')
    ax_top.set_title("Chromosome 1 5' $\\rightarrow$ 3' Sweep: Multi-Scale Velocity Analysis", fontsize=14, fontweight='bold', pad=12)
    ax_top.grid(True, linestyle='--', alpha=0.4)
    plt.setp(ax_top.get_xticklabels(), visible=False)
    
    # --- Middle Panel: Smoother Velocity & Peak/Valley Filling ---
    # Draw broad macro trend
    ax_mid.plot(bin_centers_mb, velocity_macro, color='#8e44ad', lw=2.5, label='Macro Domain Trend (~2 Mb)', zorder=4)
    # Draw fine local trend
    ax_mid.plot(bin_centers_mb, velocity_fine, color='#2980b9', lw=1.2, alpha=0.85, label='Local Velocity (~300 kb)', zorder=3)
    
    # Chromosome mean line reference
    ax_mid.axhline(mean_velocity, color='black', linestyle=':', lw=1.2, label=f'Chr1 Mean ({mean_velocity:.1f} CpGs/kb)', zorder=2)
    
    # Fill Peaks (Above Mean) and Valleys (Below Mean)
    ax_mid.fill_between(bin_centers_mb, velocity_fine, mean_velocity, 
                        where=(velocity_fine >= mean_velocity), color='#e74c3c', alpha=0.35, label='Peaks (High Density)')
    ax_mid.fill_between(bin_centers_mb, velocity_fine, mean_velocity, 
                        where=(velocity_fine < mean_velocity), color='#3498db', alpha=0.35, label='Valleys (Deserts)')
    
    ax_mid.set_ylabel('Velocity $-\\frac{dN}{dE}$ (CpGs/kb)', fontsize=11, fontweight='bold')
    ax_mid.grid(True, linestyle='--', alpha=0.4)
    ax_mid.legend(loc='upper right', frameon=True, facecolor='white', framealpha=0.9)
    ax_mid.set_ylim(0, np.percentile(raw_velocity, 99.5) * 1.1)  # Clip extreme outliers for visual clarity
    plt.setp(ax_mid.get_xticklabels(), visible=False)

    # --- Bottom Panel: 1D Karyogram Heatmap ---
    heatmap_data = velocity_fine.reshape(1, -1)
    im = ax_heat.imshow(heatmap_data, aspect='auto', cmap='YlOrRd', 
                       extent=[0, max_pos / 1e6, 0, 1],
                       vmin=0, vmax=np.percentile(velocity_fine, 98))
    
    ax_heat.set_yticks([])
    ax_heat.set_xlabel('Genomic Coordinate $E$ (Mb)', fontsize=11, fontweight='bold')
    
    # Colorbar for Heatmap
    cbar = fig.colorbar(im, ax=ax_heat, orientation='horizontal', pad=0.6, aspect=40)
    cbar.set_label('CpG Density Intensity', fontsize=9)

    out_path = output_dir / "chr1_enhanced_velocity_peaks_valleys.png"
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Enhanced visualization saved to: {out_path.resolve()}")

if __name__ == "__main__":
    plot_enhanced_velocity()
