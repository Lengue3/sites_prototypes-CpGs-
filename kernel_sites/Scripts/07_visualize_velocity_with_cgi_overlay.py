from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d

def compute_sliding_window_velocity(positions, max_pos, window_size_bp=200_000, step_size_bp=10_000):
    """
    Computes exact continuous sliding window density without histogram binning.
    Evaluates at every step_size_bp (10 kb) using fast binary search O(M log N).
    """
    eval_grid = np.arange(0, max_pos, step_size_bp)
    half_w = window_size_bp / 2.0
    
    # Fast binary search window bounds: [E - W/2, E + W/2]
    left_indices = np.searchsorted(positions, eval_grid - half_w, side='left')
    right_indices = np.searchsorted(positions, eval_grid + half_w, side='right')
    
    cpg_counts = right_indices - left_indices
    velocity_cpg_per_kb = (cpg_counts / window_size_bp) * 1_000  # CpGs / kb
    
    return eval_grid, velocity_cpg_per_kb


def plot_velocity_with_cgi_overlay(window_size_bp=200_000, step_size_bp=10_000):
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

    # 1. Load Data
    cpg_positions = np.load(cpg_file)
    cgi_df = pd.read_csv(cgi_file, sep='\t')
    
    n_cpgs = len(cpg_positions)
    max_pos = cpg_positions[-1]
    print(f"Loaded {n_cpgs:,} CpGs and {len(cgi_df):,} official CpG Islands on Chr1.")

    # 2. Continuous Sliding Window & Kernel Density Calculations
    grid_bp, boxcar_vel = compute_sliding_window_velocity(
        cpg_positions, max_pos, window_size_bp=window_size_bp, step_size_bp=step_size_bp
    )
    grid_mb = grid_bp / 1e6
    
    # Smooth over high-res 10 kb grid
    # sigma=10 -> ~100 kb Gaussian bandwidth; sigma=80 -> ~800 kb macro domain
    velocity_fine = gaussian_filter1d(boxcar_vel, sigma=10)
    velocity_macro = gaussian_filter1d(boxcar_vel, sigma=80)
    mean_velocity = np.mean(boxcar_vel)
    
    # 3. Exact Interpolation of Local Velocity at CpG Island Midpoints
    cgi_midpoints_mb = cgi_df['midpoint'].values / 1e6
    cgi_interpolated_velocity = np.interp(cgi_midpoints_mb, grid_mb, velocity_fine)
    
    # 4. Figure Layout Setup
    fig = plt.figure(figsize=(16, 11))
    gs = fig.add_gridspec(4, 1, height_ratios=[1.8, 3, 0.35, 0.35], hspace=0.18)
    
    ax_decay = fig.add_subplot(gs[0])
    ax_vel   = fig.add_subplot(gs[1], sharex=ax_decay)
    ax_heat  = fig.add_subplot(gs[2], sharex=ax_decay)
    ax_cgi   = fig.add_subplot(gs[3], sharex=ax_decay)
    
    # --- Panel 1: Decay Curve N(E) ---
    stride = max(1, n_cpgs // 50000)
    ax_decay.plot(cpg_positions[::stride] / 1e6, n_cpgs - np.arange(n_cpgs)[::stride], 
                  color='#2c3e50', lw=1.5)
    ax_decay.set_ylabel('Active Clusters ($N$)', fontsize=11, fontweight='bold')
    ax_decay.set_title("Chr1 Continuous Sliding Kernel Velocity $-\\frac{dN}{dE}$ vs. UCSC CpG Islands", 
                       fontsize=14, fontweight='bold', pad=12)
    ax_decay.grid(True, linestyle='--', alpha=0.4)
    plt.setp(ax_decay.get_xticklabels(), visible=False)
    
    # --- Panel 2: Continuous Velocity Curve with Peak/Valley Shading & Overlay ---
    ax_vel.plot(grid_mb, boxcar_vel, color='#bdc3c7', lw=0.7, alpha=0.5, 
                label='Raw Sliding Window (200 kb, step 10 kb)', zorder=2)
    ax_vel.plot(grid_mb, velocity_macro, color='#8e44ad', lw=2.2, 
                label='Macro Domain Trend (~800 kb)', zorder=3)
    ax_vel.plot(grid_mb, velocity_fine, color='#2980b9', lw=1.6, 
                label='Gaussian Kernel Density ($h=100$ kb)', zorder=4)
    
    ax_vel.axhline(mean_velocity, color='black', linestyle=':', lw=1.2, 
                   label=f'Chr1 Mean ({mean_velocity:.1f} CpGs/kb)', zorder=2)
    
    # Peak & Valley Shading
    ax_vel.fill_between(grid_mb, velocity_fine, mean_velocity,
                         where=(velocity_fine >= mean_velocity), color='#e74c3c', alpha=0.25, 
                         label='Peaks (High Density)', zorder=2)
    ax_vel.fill_between(grid_mb, velocity_fine, mean_velocity,
                         where=(velocity_fine < mean_velocity), color='#3498db', alpha=0.25, 
                         label='Valleys (Deserts)', zorder=2)
                         
    # Overlay CGI scatter points on the continuous velocity line
    ax_vel.scatter(cgi_midpoints_mb, cgi_interpolated_velocity, 
                    color='#27ae60', s=12, alpha=0.6, zorder=5, marker='o',
                    label=f'CpG Island Midpoints (n={len(cgi_df):,})')
                    
    # Baseline Rug Ticks
    ax_vel.plot(cgi_midpoints_mb, np.full_like(cgi_midpoints_mb, 0.5), 
                '|', color='#d35400', alpha=0.5, ms=8, zorder=5)
    
    ax_vel.set_ylabel('Velocity $-\\frac{dN}{dE}$ (CpGs/kb)', fontsize=11, fontweight='bold')
    ax_vel.set_ylim(0, np.percentile(boxcar_vel, 99.5) * 1.1)
    ax_vel.grid(True, linestyle='--', alpha=0.4)
    ax_vel.legend(loc='upper right', frameon=True, facecolor='white', framealpha=0.9, fontsize=9)
    plt.setp(ax_vel.get_xticklabels(), visible=False)
    
    # --- Panel 3: Continuous Velocity Heatmap Track ---
    heatmap_data = velocity_fine.reshape(1, -1)
    im = ax_heat.imshow(heatmap_data, aspect='auto', cmap='YlOrRd',
                         extent=[0, max_pos / 1e6, 0, 1],
                         vmin=0, vmax=np.percentile(velocity_fine, 98))
    ax_heat.set_yticks([])
    ax_heat.set_ylabel('Velocity', fontsize=9, fontweight='bold', rotation=0, ha='right', va='center')
    plt.setp(ax_heat.get_xticklabels(), visible=False)
    
    # --- Panel 4: Dedicated CpG Island Barcode Track ---
    ax_cgi.vlines(cgi_midpoints_mb, 0, 1, color='#c0392b', alpha=0.35, lw=0.8)
    ax_cgi.set_yticks([])
    ax_cgi.set_ylim(0, 1)
    ax_cgi.set_ylabel('CGI Track', fontsize=9, fontweight='bold', rotation=0, ha='right', va='center')
    ax_cgi.set_xlabel('Genomic Coordinate $E$ (Mb)', fontsize=11, fontweight='bold')
    ax_cgi.set_xlim(0, max_pos / 1e6)
    
    plot_path = output_dir / "chr1_enhanced_velocity_with_cgi_overlay.png"
    plt.tight_layout()
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Updated continuous velocity plot saved to: {plot_path.resolve()}")

if __name__ == "__main__":
    plot_velocity_with_cgi_overlay()
