import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Directories
INPUT_DIR = "../Output"
OUTPUT_DIR = "../Output/Scatter_Bins"
os.makedirs(OUTPUT_DIR, exist_ok=True)

NUC_FILE = os.path.join(INPUT_DIR, "windows_nuc.txt")
OUT_PLOT = os.path.join(OUTPUT_DIR, "chr1_scatter_bins.png")

def generate_binned_scatter_plot():
    print(f"Loading window counts from {NUC_FILE}...")
    df = pd.read_csv(NUC_FILE, sep='\t')
    
    # Standardize column headers
    df.rename(columns={df.columns[0]: 'chrom', df.columns[1]: 'start', df.columns[2]: 'end'}, inplace=True)
    
    col_c = [c for c in df.columns if 'num_C' in c][0]
    col_g = [c for c in df.columns if 'num_G' in c][0]
    col_gc_pct = [c for c in df.columns if 'pct_gc' in c][0]
    col_len = [c for c in df.columns if 'seq_len' in c][0]
    col_cg = df.columns[-1]  # CpG count column appended by bedtools -pattern
    
    # 1. Downsample sliding windows (50bp steps) to get non-overlapping 500bp discrete bins
    # Taking every 10th row (500bp window / 50bp step = 10)
    binned_df = df.iloc[::10].copy()
    
    # 2. Filter out unmapped / N-masked bins (where GC == 0)
    binned_df = binned_df[binned_df[col_gc_pct] > 0].copy()
    
    # 3. Compute CpG O/E Ratio
    # Expected = (count_C * count_G) / window_len
    expected_cg = (binned_df[col_c] * binned_df[col_g]) / binned_df[col_len]
    binned_df['cpg_oe'] = np.where(expected_cg > 0, binned_df[col_cg] / expected_cg, 0.0)
    
    # Cap extreme low-denominator division artifacts at 1.5 for visual clarity
    binned_df['cpg_oe_clipped'] = np.clip(binned_df['cpg_oe'], 0, 1.5)
    
    print(f"Plotting scatter map for {len(binned_df):,} discrete 500bp bins...")
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # 4. Scatter Plot: X = CpG O/E, Y = GC Content
    ax.scatter(
        binned_df['cpg_oe_clipped'], 
        binned_df[col_gc_pct], 
        s=1.5, 
        c='#2b5c8f', 
        alpha=0.08, 
        rasterized=True,
        label='500 bp Bins'
    )
    
    # 5. Threshold Lines (Classic CpG Island Criteria)
    ax.axvline(x=0.60, color='red', linestyle='--', linewidth=1.2, label='Protection Threshold (CpG O/E = 0.6)')
    ax.axhline(y=0.50, color='darkgreen', linestyle='--', linewidth=1.2, label='GC Threshold (50%)')
    ax.axvline(x=0.25, color='gray', linestyle=':', linewidth=1.0, label='Genome Decay Baseline (~0.25)')

    # Quadrant Annotations
    ax.annotate(
        'Protected CpG Islands\n(High GC & High O/E)', 
        xy=(0.85, 0.65), 
        fontsize=9, 
        fontweight='bold', 
        color='darkgreen',
        bbox=dict(boxstyle="round,pad=0.3", fc="#e6ffe6", ec="darkgreen", lw=1.2)
    )
    
    ax.annotate(
        'Bulk Decayed Background\n(Unprotected 5mC Deamination)', 
        xy=(0.25, 0.35), 
        fontsize=9, 
        color='#333333',
        bbox=dict(boxstyle="round,pad=0.3", fc="#f2f2f2", ec="gray", lw=1)
    )

    ax.annotate(
        'Low-GC Division Noise\n(AT-rich Spikes)', 
        xy=(1.1, 0.25), 
        fontsize=9, 
        color='maroon',
        bbox=dict(boxstyle="round,pad=0.3", fc="#ffe6e6", ec="maroon", lw=1)
    )

    # Styling
    ax.set_title('Chromosome 1: 500 bp Bin Scatter Plot (GC Content vs. CpG O/E)', fontsize=12, fontweight='bold')
    ax.set_xlabel('CpG Observed / Expected Ratio (X-axis)', fontsize=11, fontweight='bold')
    ax.set_ylabel('GC Content Fraction (Y-axis)', fontsize=11, fontweight='bold')
    ax.set_xlim(0.0, 1.5)
    ax.set_ylim(0.1, 0.85)
    ax.grid(True, linestyle='--', alpha=0.3)
    ax.legend(loc='upper left', frameon=True, fontsize=9)

    plt.tight_layout()
    plt.savefig(OUT_PLOT, dpi=300)
    print(f"Scatter plot saved to: {OUT_PLOT}")

if __name__ == "__main__":
    generate_binned_scatter_plot()
