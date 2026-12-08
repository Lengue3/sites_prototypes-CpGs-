import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter

# Directories
INPUT_DIR = "../Output"
OUTPUT_DIR = "../Output/KDE_Takai_Jones"
os.makedirs(OUTPUT_DIR, exist_ok=True)

NUC_FILE = os.path.join(INPUT_DIR, "windows_nuc.txt")
OUT_PLOT = os.path.join(OUTPUT_DIR, "chr1_kde_takai_jones.png")

def identify_takai_jones_islands(df_chr1, gc_col, oe_col, min_gc=0.55, min_oe=0.65, min_len=500):
    """
    Identifies contiguous CpG islands strictly adhering to Takai & Jones (2002) criteria
    on Chromosome 1 data:
    1. GC >= 55%
    2. CpG O/E >= 0.65
    3. Contiguous length >= 500 bp (requiring strictly adjacent passing 50bp steps).
    """
    print("Extracting Takai & Jones (2002) CpG Islands for Chromosome 1...")
    
    # 1. Ensure strictly sorted by start position on chromosome 1
    df_sorted = df_chr1.sort_values('start').reset_index(drop=True)
    
    # 2. Filter step windows meeting individual TJ thresholds
    valid_mask = (df_sorted[gc_col] >= min_gc) & (df_sorted[oe_col] >= min_oe)
    valid_df = df_sorted[valid_mask].copy()
    
    if valid_df.empty:
        return pd.DataFrame()

    # Determine step size (50 bp)
    step_sizes = df_sorted['start'].diff().dropna()
    step_size = int(step_sizes[step_sizes > 0].min()) if not step_sizes.empty else 50

    # 3. Group into strictly contiguous runs of passing steps
    starts = valid_df['start'].values
    ends = valid_df['end'].values
    
    merged_islands = []
    curr_start = starts[0]
    curr_end = ends[0]
    
    for i in range(1, len(valid_df)):
        # Require that the next valid window is strictly adjacent (within 1 step size)
        if starts[i] <= starts[i - 1] + step_size:
            curr_end = max(curr_end, ends[i])
        else:
            island_len = curr_end - curr_start
            if island_len >= min_len:
                merged_islands.append((curr_start, curr_end, island_len))
            curr_start = starts[i]
            curr_end = ends[i]
            
    # Finalize remaining run
    island_len = curr_end - curr_start
    if island_len >= min_len:
        merged_islands.append((curr_start, curr_end, island_len))
        
    df_tj = pd.DataFrame(merged_islands, columns=['start', 'end', 'length'])
    print(f"Identified {len(df_tj):,} verified Takai-Jones CpG islands on Chromosome 1.")
    return df_tj

def generate_takai_jones_kde_plot():
    # 1. Load Windowed Nucleotide Counts
    print(f"Loading window counts from {NUC_FILE}...")
    df = pd.read_csv(NUC_FILE, sep='\t')
    df.rename(columns={df.columns[0]: 'chrom', df.columns[1]: 'start', df.columns[2]: 'end'}, inplace=True)
    
    # CRITICAL FIX: Isolate Chromosome 1 exclusively
    chr1_target = 'chr1' if 'chr1' in df['chrom'].values else ('1' if '1' in df['chrom'].values else df['chrom'].iloc[0])
    df = df[df['chrom'] == chr1_target].copy()
    print(f"Filtered dataset to {len(df):,} windows on {chr1_target}.")

    col_c = [c for c in df.columns if 'num_C' in c][0]
    col_g = [c for c in df.columns if 'num_G' in c][0]
    col_gc_pct = [c for c in df.columns if 'pct_gc' in c][0]
    col_len = [c for c in df.columns if 'seq_len' in c][0]
    col_cg = df.columns[-1]  # CpG count column from bedtools -pattern
    
    # Calculate CpG O/E Ratio on sliding window dataframe
    expected_cg = (df[col_c] * df[col_g]) / df[col_len]
    df['cpg_oe'] = np.where(expected_cg > 0, df[col_cg] / expected_cg, 0.0)
    
    # 2. Extract Verified Takai & Jones Islands on Chr1
    df_tj = identify_takai_jones_islands(
        df, 
        gc_col=col_gc_pct, 
        oe_col='cpg_oe', 
        min_gc=0.55, 
        min_oe=0.65, 
        min_len=500
    )

    # 3. Downsample to non-overlapping 500bp discrete bins for 2D density plotting
    binned_df = df.iloc[::10].copy()
    binned_df = binned_df[binned_df[col_gc_pct] > 0].copy()
    binned_df['cpg_oe_clipped'] = np.clip(binned_df['cpg_oe'], 0, 1.5)
    
    # 4. Flag non-overlapping 500bp bins that fall inside Takai-Jones Islands
    bin_mids = ((binned_df['start'] + binned_df['end']) / 2).values
    is_in_tj = np.zeros(len(binned_df), dtype=bool)
    
    if not df_tj.empty:
        for s, e in zip(df_tj['start'].values, df_tj['end'].values):
            is_in_tj |= (bin_mids >= s) & (bin_mids <= e)
            
    binned_df['is_tj_cgi'] = is_in_tj
    tj_bins = binned_df[binned_df['is_tj_cgi']]
    
    print(f"Flagged {len(tj_bins):,} discrete 500bp bins belonging to Takai-Jones Islands.")

    # 5. Compute 2D Density Grid + Gaussian Kernel Filter
    print("Computing 2D Kernel Density Estimation (KDE)...")
    x = binned_df['cpg_oe_clipped'].values
    y = binned_df[col_gc_pct].values
    
    grid_size = 150
    x_grid = np.linspace(0.0, 1.5, grid_size)
    y_grid = np.linspace(0.1, 0.85, grid_size)
    
    H, xedges, yedges = np.histogram2d(x, y, bins=(x_grid, y_grid))
    
    # Gaussian smoothing to bridge discrete integer bands
    H_smoothed = gaussian_filter(H.T, sigma=1.8)
    H_log = np.log10(H_smoothed + 1.0)

    # 6. Render Plot
    print("Generating visualization...")
    fig, ax = plt.subplots(figsize=(11, 8.5))
    
    # Background: Smooth Topographic Density Map
    X, Y = np.meshgrid(xedges[:-1], yedges[:-1])
    contour = ax.contourf(X, Y, H_log, levels=18, cmap='Blues', alpha=0.85)
    cbar = fig.colorbar(contour, ax=ax)
    cbar.set_label('Log10 Density of 500bp Bins', fontsize=10, fontweight='bold')
    
    ax.contour(X, Y, H_log, levels=10, colors='navy', linewidths=0.4, alpha=0.5)

    # Foreground Overlay: Verified Takai & Jones (2002) Bins
    ax.scatter(
        tj_bins['cpg_oe_clipped'], 
        tj_bins[col_gc_pct], 
        s=5.0, 
        c='#ff7f0e', 
        alpha=0.7, 
        rasterized=True,
        label=f'Takai & Jones Islands ({len(tj_bins):,} bins)'
    )

    # Cutoff Reference Lines
    ax.axvline(x=0.65, color='#d62728', linestyle='--', linewidth=1.3, label='Takai & Jones O/E Threshold (0.65)')
    ax.axhline(y=0.55, color='#2ca02c', linestyle='--', linewidth=1.3, label='Takai & Jones GC Threshold (55%)')
    
    ax.axvline(x=0.60, color='gray', linestyle=':', linewidth=0.9, label='Gardiner-Frommer Cutoffs (0.60 O/E, 50% GC)')
    ax.axhline(y=0.50, color='gray', linestyle=':', linewidth=0.9)

    # Styling and Annotation
    ax.set_title('Chromosome 1: Corrected 2D KDE Map with Takai & Jones (2002) Overlay', fontsize=12, fontweight='bold')
    ax.set_xlabel('CpG Observed / Expected Ratio (X-axis)', fontsize=11, fontweight='bold')
    ax.set_ylabel('GC Content Fraction (Y-axis)', fontsize=11, fontweight='bold')
    ax.set_xlim(0.0, 1.5)
    ax.set_ylim(0.1, 0.85)
    ax.grid(True, linestyle='--', alpha=0.2, color='black')
    ax.legend(loc='upper left', frameon=True, fontsize=8.5)

    plt.tight_layout()
    plt.savefig(OUT_PLOT, dpi=300)
    print(f"Takai-Jones KDE Plot saved to: {OUT_PLOT}")

if __name__ == "__main__":
    generate_takai_jones_kde_plot()
