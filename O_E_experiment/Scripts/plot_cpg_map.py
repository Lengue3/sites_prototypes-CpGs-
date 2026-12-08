import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# File Paths
GC_FILE = "../Output/chr1_GC_content.bedgraph"
OE_FILE = "../Output/chr1_CpG_OE.bedgraph"
OUT_PLOT = "../Output/chr1_cpg_protection_map.png"

def load_bedgraph(filepath):
    """Loads a BedGraph file, skipping track lines."""
    print(f"Loading {filepath}...")
    df = pd.read_csv(
        filepath, 
        sep='\t', 
        comment='t',  # Skips 'track' line header
        header=None, 
        names=['chrom', 'start', 'end', 'value']
    )
    # Calculate window midpoint in Megabases (Mb)
    df['pos_mb'] = ((df['start'] + df['end']) / 2) / 1e6
    return df

def generate_visualization(zoom_start_mb=0.5, zoom_end_mb=2.5):
    # 1. Load Data
    df_gc = load_bedgraph(GC_FILE)
    df_oe = load_bedgraph(OE_FILE)
    
    # Merge on coordinates for aligned plotting
    merged = pd.merge(df_gc, df_oe, on=['chrom', 'start', 'end', 'pos_mb'], suffixes=('_gc', '_oe'))
    
    print("Generating plot...")
    fig, (ax_whole, ax_zoom) = plt.subplots(2, 1, figsize=(14, 8), sharey=False)
    
    # -------------------------------------------------------------
    # PANEL 1: Whole Chromosome 1 Overview (Downsampled for speed)
    # -------------------------------------------------------------
    # Downsample by taking every 10th window to render whole chromosome quickly
    step = 10
    whole_x = merged['pos_mb'].iloc[::step]
    whole_gc = merged['value_gc'].iloc[::step]
    whole_oe = merged['value_oe'].iloc[::step]
    
    ax_whole.plot(whole_x, whole_oe, color='#d95f02', alpha=0.7, linewidth=0.8, label='CpG O/E Ratio')
    ax_whole.plot(whole_x, whole_gc, color='#7570b3', alpha=0.7, linewidth=0.8, label='GC Content')
    
    # Reference Baselines
    ax_whole.axhline(y=0.6, color='red', linestyle='--', linewidth=0.8, alpha=0.7, label='CpG Island Threshold (0.6)')
    ax_whole.axhline(y=0.2, color='gray', linestyle=':', linewidth=0.8, label='Genome Decay Baseline (~0.2)')
    
    ax_whole.set_title('Chromosome 1: Whole-Chromosome CpG Decay & Protection Map', fontsize=12, fontweight='bold')
    ax_whole.set_xlabel('Genomic Position (Mb)', fontsize=10)
    ax_whole.set_ylabel('Metric Value', fontsize=10)
    ax_whole.set_ylim(0, 1.2)
    ax_whole.legend(loc='upper right', frameon=True, fontsize=8)
    ax_whole.grid(True, linestyle='--', alpha=0.3)
    
    # Highlight zoomed region on whole chrom plot
    ax_whole.axvspan(zoom_start_mb, zoom_end_mb, color='yellow', alpha=0.2, label='Zoomed Window')

    # -------------------------------------------------------------
    # PANEL 2: Zoomed High-Resolution Regional View
    # -------------------------------------------------------------
    zoom_df = merged[(merged['pos_mb'] >= zoom_start_mb) & (merged['pos_mb'] <= zoom_end_mb)]
    
    ax_zoom.plot(zoom_df['pos_mb'], zoom_df['value_oe'], color='#d95f02', linewidth=1.2, label='CpG O/E Ratio')
    ax_zoom.plot(zoom_df['pos_mb'], zoom_df['value_gc'], color='#7570b3', linewidth=1.2, label='GC Content')
    
    # Fill under CpG O/E curve where regions pass the CpG island threshold (Protected)
    ax_zoom.fill_between(
        zoom_df['pos_mb'], 
        zoom_df['value_oe'], 
        0.6, 
        where=(zoom_df['value_oe'] >= 0.6), 
        color='#d95f02', 
        alpha=0.3, 
        label='Protected CpG Regions'
    )
    
    ax_zoom.axhline(y=0.6, color='red', linestyle='--', linewidth=0.8, alpha=0.7)
    ax_zoom.axhline(y=0.2, color='gray', linestyle=':', linewidth=0.8)
    
    ax_zoom.set_title(f'Zoomed Region: {zoom_start_mb} Mb - {zoom_end_mb} Mb (High-Resolution Contrast)', fontsize=11, fontweight='bold')
    ax_zoom.set_xlabel('Genomic Position (Mb)', fontsize=10)
    ax_zoom.set_ylabel('Metric Value', fontsize=10)
    ax_zoom.set_ylim(0, 1.3)
    ax_zoom.legend(loc='upper right', frameon=True, fontsize=8)
    ax_zoom.grid(True, linestyle='--', alpha=0.3)

    # Final Layout Adjustments
    plt.tight_layout()
    plt.savefig(OUT_PLOT, dpi=300)
    print(f"Visualization saved to: {OUT_PLOT}")

if __name__ == "__main__":
    # You can change zoom_start_mb and zoom_end_mb to focus on any region of Chromosome 1
    generate_visualization(zoom_start_mb=0.5, zoom_end_mb=2.5)
