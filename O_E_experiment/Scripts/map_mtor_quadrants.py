import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# Paths
INPUT_DIR = "../Output/Four_Quadrant_Segmentation"
OUTPUT_DIR = "../Output/Four_Quadrant_Segmentation"
os.makedirs(OUTPUT_DIR, exist_ok=True)

HMM_BED_FILE = os.path.join(INPUT_DIR, "chr1_quadrants_hmm.bed")
OUT_PLOT = os.path.join(OUTPUT_DIR, "chr1_mtor_hmm_map.png")

# MTOR Coordinates (GRCh38 / hg38)
MTOR_START_MB = 11.106531
MTOR_END_MB = 11.262556
MTOR_MID_MB = (MTOR_START_MB + MTOR_END_MB) / 2.0

# Quadrant Colors
COLOR_MAP = {
    "Genomic_Desert_Bulk": "#7f7f7f",       # Gray
    "Extreme_Decay_HighGC": "#1f77b4",      # Blue
    "Protected_CpG_Islands": "#2ca02c",     # Green
    "AT_Rich_Spikes_LowGC": "#d62728"       # Red
}

def generate_hmm_map():
    print(f"Loading HMM BED segmentation from {HMM_BED_FILE}...")
    df_bed = pd.read_csv(
        HMM_BED_FILE, 
        sep='\t', 
        names=['chrom', 'chromStart', 'chromEnd', 'name', 'length']
    )

    df_bed['start_mb'] = df_bed['chromStart'] / 1e6
    df_bed['end_mb'] = df_bed['chromEnd'] / 1e6
    df_bed['len_mb'] = df_bed['length'] / 1e6

    print(f"Loaded {len(df_bed):,} contiguous HMM domains.")

    # 2-Panel Figure Setup
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 7), gridspec_kw={'height_ratios': [1, 1.3]})

    # -------------------------------------------------------------
    # PANEL 1: Whole Chromosome 1 HMM Track (0 - 248 Mb)
    # -------------------------------------------------------------
    print("Plotting whole-chromosome HMM track...")
    for category, group in df_bed.groupby('name'):
        xranges = list(zip(group['start_mb'], group['len_mb']))
        color = COLOR_MAP.get(category, 'black')
        ax1.broken_barh(xranges, (0.3, 0.4), facecolors=color, edgecolor='none')

    # MTOR Locus Line
    ax1.axvline(x=MTOR_MID_MB, color='red', linestyle='--', linewidth=1.5, alpha=0.85)
    ax1.text(
        MTOR_MID_MB + 2.0, 0.75, 
        f'MTOR Locus (~11.18 Mb)', 
        color='red', fontsize=10, fontweight='bold', ha='left', va='center'
    )

    ax1.set_xlim(0, df_bed['end_mb'].max())
    ax1.set_ylim(0.1, 0.9)
    ax1.set_yticks([])
    ax1.set_title('Chromosome 1: 4-State HMM Viterbi Segmentation Map (0 - 248 Mb)', fontsize=12, fontweight='bold')
    ax1.set_xlabel('Genomic Position (Mb)', fontsize=10, fontweight='bold')
    ax1.grid(True, axis='x', linestyle='--', alpha=0.3)

    # -------------------------------------------------------------
    # PANEL 2: Zoomed MTOR Region View (10.80 Mb - 11.50 Mb)
    # -------------------------------------------------------------
    zoom_start_mb = 10.80
    zoom_end_mb = 11.50
    
    print(f"Plotting zoomed MTOR HMM track ({zoom_start_mb:.2f} Mb - {zoom_end_mb:.2f} Mb)...")
    df_zoom = df_bed[(df_bed['end_mb'] >= zoom_start_mb) & (df_bed['start_mb'] <= zoom_end_mb)]

    # Draw HMM Domains
    for category, group in df_zoom.groupby('name'):
        xranges = list(zip(group['start_mb'], group['len_mb']))
        color = COLOR_MAP.get(category, 'black')
        ax2.broken_barh(xranges, (0.50, 0.35), facecolors=color, edgecolor='none')

    # Draw MTOR Gene Body Model
    mtor_len_mb = MTOR_END_MB - MTOR_START_MB
    ax2.broken_barh([(MTOR_START_MB, mtor_len_mb)], (0.15, 0.20), facecolors='#800080', edgecolor='black', linewidth=0.8)
    
    ax2.text(
        MTOR_MID_MB, 0.25, 
        f'MTOR Gene Body ({MTOR_START_MB:.3f} - {MTOR_END_MB:.3f} Mb | ~156 kb)', 
        color='white', fontsize=9, fontweight='bold', ha='center', va='center'
    )

    # Highlight MTOR Promoter Position
    ax2.annotate(
        'MTOR Promoter\n(HMM Protected State)', 
        xy=(MTOR_END_MB, 0.86), 
        xytext=(MTOR_END_MB + 0.08, 0.90),
        arrowprops=dict(facecolor='black', shrink=0.05, width=1, headwidth=6),
        fontsize=9, fontweight='bold', ha='left'
    )

    ax2.set_xlim(zoom_start_mb, zoom_end_mb)
    ax2.set_ylim(0.05, 1.05)
    ax2.set_yticks([0.25, 0.675])
    ax2.set_yticklabels(['Gene Model', 'HMM Decoded State'], fontsize=9, fontweight='bold')
    ax2.set_title(f'Zoomed MTOR Locus View ({zoom_start_mb:.2f} Mb - {zoom_end_mb:.2f} Mb) [HMM Decoded]', fontsize=12, fontweight='bold')
    ax2.set_xlabel('Genomic Position (Mb)', fontsize=10, fontweight='bold')
    ax2.grid(True, axis='x', linestyle='--', alpha=0.3)

    # Legend
    legend_patches = [
        mpatches.Patch(color=COLOR_MAP["Genomic_Desert_Bulk"], label='Genomic Desert (Low GC, Low O/E)'),
        mpatches.Patch(color=COLOR_MAP["Extreme_Decay_HighGC"], label='High-GC Decay (High GC, Low O/E)'),
        mpatches.Patch(color=COLOR_MAP["Protected_CpG_Islands"], label='Protected CpG Islands (High GC, High O/E)'),
        mpatches.Patch(color=COLOR_MAP["AT_Rich_Spikes_LowGC"], label='AT-Rich Spikes (Low GC, High O/E)'),
        mpatches.Patch(color='#800080', label='MTOR Gene Locus')
    ]
    
    fig.legend(
        handles=legend_patches, 
        loc='upper center', 
        bbox_to_anchor=(0.5, 0.02), 
        ncol=3, 
        frameon=True, 
        fontsize=9
    )

    plt.tight_layout()
    plt.subplots_adjust(hspace=0.45)
    plt.savefig(OUT_PLOT, dpi=300, bbox_inches='tight')
    print(f"HMM visualization plot saved to: {OUT_PLOT}")

if __name__ == "__main__":
    generate_hmm_map()
