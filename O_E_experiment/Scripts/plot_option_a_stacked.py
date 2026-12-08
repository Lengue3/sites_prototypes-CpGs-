import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Directories
INPUT_DIR = "../Output"
OUTPUT_DIR = "../Output/Option_A"
os.makedirs(OUTPUT_DIR, exist_ok=True)

GC_FILE = os.path.join(INPUT_DIR, "chr1_GC_content.bedgraph")
OE_FILE = os.path.join(INPUT_DIR, "chr1_CpG_OE.bedgraph")
OUT_PLOT = os.path.join(OUTPUT_DIR, "chr1_stacked_tracks.png")

def load_bedgraph(filepath):
    print(f"Loading {filepath}...")
    df = pd.read_csv(
        filepath, 
        sep='\t', 
        comment='t', 
        header=None, 
        names=['chrom', 'start', 'end', 'value']
    )
    df['pos_mb'] = ((df['start'] + df['end']) / 2) / 1e6
    return df

def generate_stacked_plot(start_mb=0.5, end_mb=5.0):
    # 1. Load Data
    df_gc = load_bedgraph(GC_FILE)
    df_oe = load_bedgraph(OE_FILE)
    
    # Merge datasets
    merged = pd.merge(df_gc, df_oe, on=['chrom', 'start', 'end', 'pos_mb'], suffixes=('_gc', '_oe'))
    
    # Cap extreme CpG O/E artifacts (denominator explosions) at 1.5
    merged['value_oe'] = np.clip(merged['value_oe'], 0, 1.5)
    
    # Filter to regional zoom interval for clean visualization
    region = merged[(merged['pos_mb'] >= start_mb) & (merged['pos_mb'] <= end_mb)].copy()
    
    # Calculate High-Confidence Protection (O/E >= 0.6 AND GC >= 0.5)
    region['is_protected'] = (region['value_oe'] >= 0.6) & (region['value_gc'] >= 0.5)
    region['protected_score'] = np.where(region['is_protected'], region['value_oe'], 0.0)

    print("Generating Stacked Genome Tracks...")
    fig, (ax_gc, ax_oe, ax_prot) = plt.subplots(3, 1, figsize=(14, 9), sharex=True)

    # -------------------------------------------------------------
    # TRACK 1: GC Content
    # -------------------------------------------------------------
    ax_gc.plot(region['pos_mb'], region['value_gc'], color='#7570b3', linewidth=1.0, label='GC Content')
    ax_gc.axhline(y=0.5, color='black', linestyle='--', linewidth=0.8, alpha=0.7, label='50% GC Cutoff')
    ax_gc.set_ylabel('GC Content', fontsize=10, fontweight='bold')
    ax_gc.set_ylim(0.2, 0.8)
    ax_gc.grid(True, linestyle='--', alpha=0.3)
    ax_gc.legend(loc='upper right', frameon=True, fontsize=8)
    ax_gc.set_title(f'Chromosome 1 Stacked Browser Tracks ({start_mb} Mb - {end_mb} Mb)', fontsize=12, fontweight='bold')

    # -------------------------------------------------------------
    # TRACK 2: Unfiltered CpG O/E Ratio
    # -------------------------------------------------------------
    ax_oe.plot(region['pos_mb'], region['value_oe'], color='#d95f02', linewidth=1.0, label='Raw CpG O/E')
    ax_oe.axhline(y=0.6, color='red', linestyle='--', linewidth=0.8, alpha=0.7, label='Protection Threshold (0.6)')
    ax_oe.axhline(y=0.2, color='gray', linestyle=':', linewidth=0.8, label='Decay Baseline (~0.2)')
    ax_oe.set_ylabel('CpG O/E Ratio', fontsize=10, fontweight='bold')
    ax_oe.set_ylim(0, 1.5)
    ax_oe.grid(True, linestyle='--', alpha=0.3)
    ax_oe.legend(loc='upper right', frameon=True, fontsize=8)

    # -------------------------------------------------------------
    # TRACK 3: High-Confidence Decay-Protected Regions
    # -------------------------------------------------------------
    ax_prot.plot(region['pos_mb'], region['protected_score'], color='#2ca02c', linewidth=1.0)
    ax_prot.fill_between(region['pos_mb'], region['protected_score'], 0, color='#2ca02c', alpha=0.4, label='Protected CpG Islands (GC>=50% & O/E>=0.6)')
    ax_prot.set_ylabel('Protection Index', fontsize=10, fontweight='bold')
    ax_prot.set_xlabel('Genomic Position (Mb)', fontsize=11, fontweight='bold')
    ax_prot.set_ylim(0, 1.5)
    ax_prot.grid(True, linestyle='--', alpha=0.3)
    ax_prot.legend(loc='upper right', frameon=True, fontsize=8)

    plt.tight_layout()
    plt.savefig(OUT_PLOT, dpi=300)
    print(f"Option A Plot saved to: {OUT_PLOT}")

if __name__ == "__main__":
    # Scans a 4.5 Mb region to showcase high-resolution promoter peaks cleanly
    generate_stacked_plot(start_mb=0.5, end_mb=5.0)
