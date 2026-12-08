import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Directories
INPUT_DIR = "../Output"
OUTPUT_DIR = "../Output/Option_D"
os.makedirs(OUTPUT_DIR, exist_ok=True)

GC_FILE = os.path.join(INPUT_DIR, "chr1_GC_content.bedgraph")
OE_FILE = os.path.join(INPUT_DIR, "chr1_CpG_OE.bedgraph")
OUT_PLOT = os.path.join(OUTPUT_DIR, "chr1_threshold_fill.png")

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

def generate_threshold_fill_plot(start_mb=0.5, end_mb=3.5):
    # 1. Load Data
    df_gc = load_bedgraph(GC_FILE)
    df_oe = load_bedgraph(OE_FILE)
    
    # Merge datasets
    merged = pd.merge(df_gc, df_oe, on=['chrom', 'start', 'end', 'pos_mb'], suffixes=('_gc', '_oe'))
    
    # Cap extreme division artifacts at 1.5
    merged['value_oe'] = np.clip(merged['value_oe'], 0, 1.5)
    
    # 2. Regional Zoom Window
    region = merged[(merged['pos_mb'] >= start_mb) & (merged['pos_mb'] <= end_mb)].copy()
    
    # 3. Apply GC Masking (Require GC >= 45% to suppress low-denominator AT noise)
    region['clean_oe'] = np.where(region['value_gc'] >= 0.45, region['value_oe'], np.nan)

    print("Generating Signal-Bounded Threshold Fill Plot...")
    fig, ax = plt.subplots(figsize=(14, 6))

    # Single clean O/E signal line
    ax.plot(region['pos_mb'], region['clean_oe'], color='#333333', linewidth=0.9, alpha=0.85, label='Cleaned CpG O/E Ratio (GC >= 45%)')

    # Threshold Reference Lines
    ax.axhline(y=0.60, color='#2ca02c', linestyle='--', linewidth=1.2, alpha=0.9, label='Protection Cutoff (0.60)')
    ax.axhline(y=0.30, color='#7f7f7f', linestyle=':', linewidth=1.2, alpha=0.9, label='Decay Baseline (0.30)')

    # FILL 1: Protected CpG Islands (Green) - Shaded area ABOVE 0.60
    is_protected = (region['clean_oe'] >= 0.60) & (region['value_gc'] >= 0.50)
    ax.fill_between(
        region['pos_mb'], 
        region['clean_oe'], 
        0.60, 
        where=is_protected, 
        color='#2ca02c', 
        alpha=0.5, 
        label='Protected CpG Islands (GC>=50% & O/E>=0.6)'
    )

    # FILL 2: Decayed Background DNA (Gray) - Shaded area BELOW 0.30
    is_decayed = (region['clean_oe'] <= 0.30)
    ax.fill_between(
        region['pos_mb'], 
        region['clean_oe'], 
        0.30, 
        where=is_decayed, 
        color='#7f7f7f', 
        alpha=0.35, 
        label='Decayed Baseline DNA (O/E <= 0.3)'
    )

    # Annotations and Styling
    ax.set_title(f'Chromosome 1: Bounded CpG Decay & Protection Signal ({start_mb} Mb - {end_mb} Mb)', fontsize=12, fontweight='bold')
    ax.set_xlabel('Genomic Position (Mb)', fontsize=11, fontweight='bold')
    ax.set_ylabel('CpG Observed / Expected Ratio', fontsize=11, fontweight='bold')
    ax.set_ylim(0.0, 1.4)
    ax.grid(True, linestyle='--', alpha=0.3)
    ax.legend(loc='upper right', frameon=True, fontsize=9)

    plt.tight_layout()
    plt.savefig(OUT_PLOT, dpi=300)
    print(f"Option D Plot saved to: {OUT_PLOT}")

if __name__ == "__main__":
    generate_threshold_fill_plot(start_mb=0.5, end_mb=3.5)
