import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# Directories
INPUT_DIR = "../Output/Four_Quadrant_Segmentation"
OUTPUT_DIR = "../Output/Four_Quadrant_Segmentation"
os.makedirs(OUTPUT_DIR, exist_ok=True)

BED_FILE = os.path.join(INPUT_DIR, "chr1_quadrants.bed")
OUT_PLOT = os.path.join(OUTPUT_DIR, "chr1_quadrant_genome_map.png")

# Domain Colors
COLOR_MAP = {
    "Genomic_Desert_Bulk": "#7f7f7f",       # Gray
    "Extreme_Decay_HighGC": "#1f77b4",      # Blue
    "Protected_CpG_Islands": "#2ca02c",     # Green
    "AT_Rich_Spikes_LowGC": "#d62728"       # Red
}

def generate_genome_map():
    print(f"Loading BED file from {BED_FILE}...")
    df_bed = pd.read_csv(
        BED_FILE, 
        sep='\t', 
        names=['chrom', 'chromStart', 'chromEnd', 'name', 'length']
    )
    
    print(f"Loaded {len(df_bed):,} regions spanning Chromosome 1.")

    # Convert coordinates to Megabases (Mb)
    df_bed['start_mb'] = df_bed['chromStart'] / 1e6
    df_bed['end_mb'] = df_bed['chromEnd'] / 1e6
    df_bed['len_mb'] = df_bed['length'] / 1e6

    # Figure Layout
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 6), gridspec_kw={'height_ratios': [1, 1]})

    # -------------------------------------------------------------
    # PANEL 1: Whole Chromosome 1 Track (0 - 248 Mb)
    # -------------------------------------------------------------
    print("Building whole-chromosome linear track...")
    for category, group in df_bed.groupby('name'):
        xranges = list(zip(group['start_mb'], group['len_mb']))
        color = COLOR_MAP.get(category, 'black')
        
        # FIX: edgecolor='none' prevents border blackouts on micro-segments
        ax1.broken_barh(xranges, (0.3, 0.4), facecolors=color, edgecolor='none')

    ax1.set_xlim(0, df_bed['end_mb'].max())
    ax1.set_ylim(0.1, 0.9)
    ax1.set_yticks([])
    ax1.set_title('Chromosome 1: Full Genomic Sequence Map (0 - 248 Mb)', fontsize=12, fontweight='bold')
    ax1.set_xlabel('Genomic Position (Mb)', fontsize=10, fontweight='bold')
    ax1.grid(True, axis='x', linestyle='--', alpha=0.3)

    # -------------------------------------------------------------
    # PANEL 2: Zoomed-in 10 Mb Region View (10 Mb - 20 Mb)
    # -------------------------------------------------------------
    zoom_start_mb = 10.0
    zoom_end_mb = 20.0
    
    print(f"Building zoomed-in track view ({zoom_start_mb:.0f} Mb - {zoom_end_mb:.0f} Mb)...")
    df_zoom = df_bed[(df_bed['end_mb'] >= zoom_start_mb) & (df_bed['start_mb'] <= zoom_end_mb)]

    for category, group in df_zoom.groupby('name'):
        xranges = list(zip(group['start_mb'], group['len_mb']))
        color = COLOR_MAP.get(category, 'black')
        
        # FIX: edgecolor='none' removes black stroke overlap
        ax2.broken_barh(xranges, (0.3, 0.4), facecolors=color, edgecolor='none')

    ax2.set_xlim(zoom_start_mb, zoom_end_mb)
    ax2.set_ylim(0.1, 0.9)
    ax2.set_yticks([])
    ax2.set_title(f'Zoomed Region View ({zoom_start_mb:.0f} Mb - {zoom_end_mb:.0f} Mb): Fine Structural Distribution', fontsize=12, fontweight='bold')
    ax2.set_xlabel('Genomic Position (Mb)', fontsize=10, fontweight='bold')
    ax2.grid(True, axis='x', linestyle='--', alpha=0.3)

    # Legend Construction
    legend_patches = [
        mpatches.Patch(color=COLOR_MAP["Genomic_Desert_Bulk"], label='Genomic Desert (Low GC, Low O/E)'),
        mpatches.Patch(color=COLOR_MAP["Extreme_Decay_HighGC"], label='High-GC Decay (High GC, Low O/E)'),
        mpatches.Patch(color=COLOR_MAP["Protected_CpG_Islands"], label='Protected CpG Islands (High GC, High O/E)'),
        mpatches.Patch(color=COLOR_MAP["AT_Rich_Spikes_LowGC"], label='AT-Rich Spikes (Low GC, High O/E)')
    ]
    
    fig.legend(
        handles=legend_patches, 
        loc='upper center', 
        bbox_to_anchor=(0.5, 0.02), 
        ncol=2, 
        frameon=True, 
        fontsize=9.5
    )

    plt.tight_layout()
    plt.subplots_adjust(hspace=0.55)
    
    # FIX: bbox_inches='tight' prevents legend clipping at bottom border
    plt.savefig(OUT_PLOT, dpi=300, bbox_inches='tight')
    print(f"Corrected genome map saved to: {OUT_PLOT}")

if __name__ == "__main__":
    generate_genome_map()
