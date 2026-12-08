import os
import gzip
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter

# Directories
INPUT_DIR = "../Output"
UCSC_CGI_FILE = "../../Input/cpgIslandExt.txt.gz"
OUTPUT_DIR = "../Output/KDE_CpG_Islands"
os.makedirs(OUTPUT_DIR, exist_ok=True)

NUC_FILE = os.path.join(INPUT_DIR, "windows_nuc.txt")
OUT_PLOT = os.path.join(OUTPUT_DIR, "chr1_kde_cpg_islands.png")

def load_ucsc_cpg_islands(filepath, target_chrom="chr1"):
    """Reads UCSC cpgIslandExt.txt.gz table and extracts chr1 intervals."""
    print(f"Loading UCSC CpG Island annotations from {filepath}...")
    
    # UCSC cpgIslandExt table schema typically has bin, chrom, chromStart, chromEnd, name...
    cgi_list = []
    with gzip.open(filepath, 'rt') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) >= 4:
                # Handle optional 'bin' column at index 0
                chrom_idx = 1 if parts[1].startswith('chr') else 0
                chrom = parts[chrom_idx]
                
                if chrom == target_chrom:
                    start = int(parts[chrom_idx + 1])
                    end = int(parts[chrom_idx + 2])
                    cgi_list.append((start, end))
                    
    df_cgi = pd.DataFrame(cgi_list, columns=['start', 'end'])
    print(f"Found {len(df_cgi):,} annotated CpG islands on {target_chrom}.")
    return df_cgi

def generate_kde_cpg_plot():
    # 1. Load Windowed Nucleotide Counts
    print(f"Loading window counts from {NUC_FILE}...")
    df = pd.read_csv(NUC_FILE, sep='\t')
    df.rename(columns={df.columns[0]: 'chrom', df.columns[1]: 'start', df.columns[2]: 'end'}, inplace=True)
    
    col_c = [c for c in df.columns if 'num_C' in c][0]
    col_g = [c for c in df.columns if 'num_G' in c][0]
    col_gc_pct = [c for c in df.columns if 'pct_gc' in c][0]
    col_len = [c for c in df.columns if 'seq_len' in c][0]
    col_cg = df.columns[-1]  # CpG count column from bedtools -pattern
    
    # Downsample to non-overlapping 500bp discrete bins
    binned_df = df.iloc[::10].copy()
    binned_df = binned_df[binned_df[col_gc_pct] > 0].copy()
    
    # Calculate CpG O/E Ratio
    expected_cg = (binned_df[col_c] * binned_df[col_g]) / binned_df[col_len]
    binned_df['cpg_oe'] = np.where(expected_cg > 0, binned_df[col_cg] / expected_cg, 0.0)
    binned_df['cpg_oe_clipped'] = np.clip(binned_df['cpg_oe'], 0, 1.5)
    
    # 2. Match Bins against UCSC Annotated CpG Islands
    df_cgi = load_ucsc_cpg_islands(UCSC_CGI_FILE, target_chrom="chr1")
    
    # Perform fast interval overlap check
    cgi_starts = df_cgi['start'].values
    cgi_ends = df_cgi['end'].values
    
    bin_mids = ((binned_df['start'] + binned_df['end']) / 2).values
    
    # Find bins whose midpoints lie within an annotated CpG island
    is_in_cgi = np.zeros(len(binned_df), dtype=bool)
    for s, e in zip(cgi_starts, cgi_ends):
        is_in_cgi |= (bin_mids >= s) & (bin_mids <= e)
        
    binned_df['is_cgi'] = is_in_cgi
    cgi_bins = binned_df[binned_df['is_cgi']]
    
    print(f"Identified {len(cgi_bins):,} 500bp bins overlapping annotated CpG islands.")

    # 3. Compute 2D Density Grid + Gaussian Smoothing (Removes Integer Bands)
    print("Computing 2D Kernel Density Estimation (KDE)...")
    x = binned_df['cpg_oe_clipped'].values
    y = binned_df[col_gc_pct].values
    
    # Fine grid resolution
    grid_size = 150
    x_grid = np.linspace(0.0, 1.5, grid_size)
    y_grid = np.linspace(0.1, 0.85, grid_size)
    
    H, xedges, yedges = np.histogram2d(x, y, bins=(x_grid, y_grid))
    
    # Apply 2D Gaussian Kernel Filter to smooth out discrete integer step lines
    H_smoothed = gaussian_filter(H.T, sigma=1.8)
    # Log transform to make low-density background contours visible
    H_log = np.log10(H_smoothed + 1.0)

    # 4. Render Plot
    print("Generating visualization...")
    fig, ax = plt.subplots(figsize=(11, 8.5))
    
    # Background: Smooth Topographic Contour Map
    X, Y = np.meshgrid(xedges[:-1], yedges[:-1])
    contour = ax.contourf(
        X, Y, H_log, 
        levels=18, 
        cmap='Blues', 
        alpha=0.85
    )
    cbar = fig.colorbar(contour, ax=ax)
    cbar.set_label('Log10 Density of 500bp Bins', fontsize=10, fontweight='bold')

    # Contour elevation lines for structural clarity
    ax.contour(X, Y, H_log, levels=10, colors='navy', linewidths=0.4, alpha=0.5)

    # Foreground Overlay: Official UCSC CpG Island Bins
    ax.scatter(
        cgi_bins['cpg_oe_clipped'], 
        cgi_bins[col_gc_pct], 
        s=4.0, 
        c='#e41a1c', 
        alpha=0.6, 
        rasterized=True,
        label=f'UCSC Annotated Islands ({len(cgi_bins):,} bins)'
    )

    # Reference Thresholds
    ax.axvline(x=0.60, color='crimson', linestyle='--', linewidth=1.2, label='Protection Threshold (O/E = 0.6)')
    ax.axhline(y=0.50, color='darkgreen', linestyle='--', linewidth=1.2, label='GC Cutoff (50%)')
    ax.axvline(x=0.25, color='gray', linestyle=':', linewidth=1.0, label='Genome Decay Baseline (~0.25)')

    # Styling and Labels
    ax.set_title('Chromosome 1: 2D KDE Density Map with UCSC CpG Island Overlay', fontsize=12, fontweight='bold')
    ax.set_xlabel('CpG Observed / Expected Ratio (X-axis)', fontsize=11, fontweight='bold')
    ax.set_ylabel('GC Content Fraction (Y-axis)', fontsize=11, fontweight='bold')
    ax.set_xlim(0.0, 1.5)
    ax.set_ylim(0.1, 0.85)
    ax.grid(True, linestyle='--', alpha=0.2, color='black')
    ax.legend(loc='upper left', frameon=True, fontsize=9)

    plt.tight_layout()
    plt.savefig(OUT_PLOT, dpi=300)
    print(f"KDE Plot saved to: {OUT_PLOT}")

if __name__ == "__main__":
    generate_kde_cpg_plot()
