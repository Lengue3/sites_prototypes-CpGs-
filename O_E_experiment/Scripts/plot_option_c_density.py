import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

# Directories
INPUT_DIR = "../Output"
OUTPUT_DIR = "../Output/Option_C"
os.makedirs(OUTPUT_DIR, exist_ok=True)

GC_FILE = os.path.join(INPUT_DIR, "chr1_GC_content.bedgraph")
OE_FILE = os.path.join(INPUT_DIR, "chr1_CpG_OE.bedgraph")
OUT_PLOT = os.path.join(OUTPUT_DIR, "chr1_2d_density_map.png")

def load_bedgraph(filepath):
    print(f"Loading {filepath}...")
    df = pd.read_csv(
        filepath, 
        sep='\t', 
        comment='t', 
        header=None, 
        names=['chrom', 'start', 'end', 'value']
    )
    return df

def generate_density_plot():
    # 1. Load Data
    df_gc = load_bedgraph(GC_FILE)
    df_oe = load_bedgraph(OE_FILE)
    
    # Merge datasets on genomic coordinates
    merged = pd.merge(df_gc, df_oe, on=['chrom', 'start', 'end'], suffixes=('_gc', '_oe'))
    
    # Filter out completely unmapped or N-masked regions
    merged = merged[(merged['value_gc'] > 0) & (merged['value_oe'] > 0)].copy()
    
    # Cap extreme O/E division artifacts at 1.5 for clean plotting
    merged['value_oe'] = np.clip(merged['value_oe'], 0, 1.5)
    
    print("Generating 2D Hexbin Density Map...")
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # 2. Render 2D Hexbin Heatmap (Log-scaled color intensity for 5M points)
    hb = ax.hexbin(
        merged['value_gc'], 
        merged['value_oe'], 
        gridsize=120, 
        cmap='magma', 
        bins='log', 
        mincnt=1,
        edgecolors='none'
    )
    
    # Colorbar
    cb = fig.colorbar(hb, ax=ax)
    cb.set_label('Log10 Number of 500bp Genomic Windows', fontsize=10, fontweight='bold')
    
    # 3. Reference Lines (Classical CpG Island Cutoffs)
    ax.axvline(x=0.50, color='cyan', linestyle='--', linewidth=1.2, label='GC Cutoff (50%)')
    ax.axhline(y=0.60, color='cyan', linestyle=':', linewidth=1.2, label='Protection Cutoff (O/E = 0.6)')
    ax.axhline(y=0.25, color='gray', linestyle='--', linewidth=1.0, alpha=0.7, label='Decay Baseline (~0.25)')

    # 4. Annotate Population Clusters
    # Protected CpG Islands (Top Right)
    ax.annotate(
        'Protected CpG Islands\n(GC >= 50% & O/E >= 0.6)', 
        xy=(0.62, 0.85), 
        xytext=(0.68, 1.2),
        arrowprops=dict(facecolor='cyan', shrink=0.05, width=1, headwidth=6),
        fontsize=9, fontweight='bold', color='black',
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="cyan", lw=1.5)
    )
    
    # Bulk Genome Background (Middle/Lower)
    ax.annotate(
        'Decayed Genome Background\n(Unprotected 5mC Deamination)', 
        xy=(0.40, 0.25), 
        xytext=(0.15, 0.10),
        arrowprops=dict(facecolor='gray', shrink=0.05, width=1, headwidth=6),
        fontsize=9, color='black',
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", lw=1)
    )

    # AT-rich Division Artifacts (Top Left)
    ax.annotate(
        'Low-Denominator Artifacts\n(AT-rich Noise)', 
        xy=(0.25, 0.9), 
        xytext=(0.12, 1.3),
        arrowprops=dict(facecolor='red', shrink=0.05, width=1, headwidth=6),
        fontsize=9, color='black',
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="red", lw=1)
    )

    # Labels and Limits
    ax.set_title('Chromosome 1: Global CpG Protection vs. GC Density Distribution', fontsize=12, fontweight='bold')
    ax.set_xlabel('GC Content (Fraction)', fontsize=11, fontweight='bold')
    ax.set_ylabel('CpG Observed / Expected Ratio', fontsize=11, fontweight='bold')
    ax.set_xlim(0.1, 0.85)
    ax.set_ylim(0.0, 1.5)
    ax.grid(True, linestyle='--', alpha=0.2, color='white')
    ax.legend(loc='upper right', frameon=True, fontsize=8)

    plt.tight_layout()
    plt.savefig(OUT_PLOT, dpi=300)
    print(f"Option C Plot saved to: {OUT_PLOT}")

if __name__ == "__main__":
    generate_density_plot()
