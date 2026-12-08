import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Directories
INPUT_DIR = "../Output"
OUTPUT_DIR = "../Output/Option_B"
os.makedirs(OUTPUT_DIR, exist_ok=True)

GC_FILE = os.path.join(INPUT_DIR, "chr1_GC_content.bedgraph")
OE_FILE = os.path.join(INPUT_DIR, "chr1_CpG_OE.bedgraph")
OUT_PLOT = os.path.join(OUTPUT_DIR, "chr1_multiscale_view.png")

def load_bedgraph(filepath):
    print(f"Loading {filepath}...")
    df = pd.read_csv(
        filepath, 
        sep='\t', 
        comment='t', 
        header=None, 
        names=['chrom', 'start', 'end', 'value']
    )
    # Convert midpoint coordinates to Megabases (Mb)
    df['pos_mb'] = ((df['start'] + df['end']) / 2) / 1e6
    return df

def generate_multiscale_plot(micro_start_mb=1.0, micro_end_mb=1.5, smooth_window=1000):
    # 1. Load Data
    df_gc = load_bedgraph(GC_FILE)
    df_oe = load_bedgraph(OE_FILE)
    
    # Merge on coordinates
    merged = pd.merge(df_gc, df_oe, on=['chrom', 'start', 'end', 'pos_mb'], suffixes=('_gc', '_oe'))
    
    # Cap extreme artifact spikes at 1.5
    merged['value_oe'] = np.clip(merged['value_oe'], 0, 1.5)
    
    # 2. Macro Smooth Track: 1000 steps * 50bp step size = 50kb rolling average
    print("Computing 50 kb smoothed macro tracks...")
    merged['oe_smooth'] = merged['value_oe'].rolling(window=smooth_window, center=True, min_periods=10).mean()
    merged['gc_smooth'] = merged['value_gc'].rolling(window=smooth_window, center=True, min_periods=10).mean()
    
    fig, (ax_macro, ax_micro) = plt.subplots(2, 1, figsize=(14, 9))
    
    # -------------------------------------------------------------
    # PANEL 1: Macro View (Whole Chromosome 1, 50 kb Smooth)
    # -------------------------------------------------------------
    # Downsample slightly after smoothing for lightweight rendering
    macro_df = merged.iloc[::10]
    
    ax_macro.plot(macro_df['pos_mb'], macro_df['oe_smooth'], color='#d95f02', linewidth=1.5, label='Smoothed CpG O/E (50 kb window)')
    ax_macro.plot(macro_df['pos_mb'], macro_df['gc_smooth'], color='#7570b3', linewidth=1.5, label='Smoothed GC Content')
    ax_macro.axhline(y=0.6, color='red', linestyle='--', linewidth=0.8, alpha=0.7, label='Protection Threshold (0.6)')
    ax_macro.axhline(y=0.2, color='gray', linestyle=':', linewidth=0.8, label='Decay Baseline (~0.2)')
    
    # Highlight the location of the Micro Window on the macro plot
    ax_macro.axvspan(micro_start_mb, micro_end_mb, color='#2ca02c', alpha=0.3, label='High-Res Micro Window')
    
    ax_macro.set_title('Macro View: Chromosome-Wide Trends (50 kb Rolling Average)', fontsize=12, fontweight='bold')
    ax_macro.set_xlabel('Genomic Position (Mb)', fontsize=10, fontweight='bold')
    ax_macro.set_ylabel('Smoothed Metric Value', fontsize=10, fontweight='bold')
    ax_macro.set_ylim(0, 1.0)
    ax_macro.grid(True, linestyle='--', alpha=0.3)
    ax_macro.legend(loc='upper right', frameon=True, fontsize=8)

    # -------------------------------------------------------------
    # PANEL 2: Micro View (500 kb Locus at High 500 bp Resolution)
    # -------------------------------------------------------------
    micro_df = merged[(merged['pos_mb'] >= micro_start_mb) & (merged['pos_mb'] <= micro_end_mb)].copy()
    
    ax_micro.plot(micro_df['pos_mb'], micro_df['value_oe'], color='#d95f02', linewidth=1.0, label='Raw CpG O/E (500 bp window)')
    ax_micro.plot(micro_df['pos_mb'], micro_df['value_gc'], color='#7570b3', linewidth=1.0, alpha=0.7, label='Raw GC Content')
    
    # Fill true protected CpG islands (O/E >= 0.6 AND GC >= 50%)
    is_protected = (micro_df['value_oe'] >= 0.6) & (micro_df['value_gc'] >= 0.5)
    ax_micro.fill_between(
        micro_df['pos_mb'], 
        micro_df['value_oe'], 
        0.6, 
        where=is_protected, 
        color='#2ca02c', 
        alpha=0.5, 
        label='Protected CpG Islands (GC>=50% & O/E>=0.6)'
    )
    
    ax_micro.axhline(y=0.6, color='red', linestyle='--', linewidth=0.8, alpha=0.7)
    ax_micro.axhline(y=0.2, color='gray', linestyle=':', linewidth=0.8)
    
    ax_micro.set_title(f'Micro View: High-Resolution Locus ({micro_start_mb} Mb - {micro_end_mb} Mb)', fontsize=12, fontweight='bold')
    ax_micro.set_xlabel('Genomic Position (Mb)', fontsize=10, fontweight='bold')
    ax_micro.set_ylabel('Metric Value', fontsize=10, fontweight='bold')
    ax_micro.set_ylim(0, 1.4)
    ax_micro.grid(True, linestyle='--', alpha=0.3)
    ax_micro.legend(loc='upper right', frameon=True, fontsize=8)

    plt.tight_layout()
    plt.savefig(OUT_PLOT, dpi=300)
    print(f"Option B Plot saved to: {OUT_PLOT}")

if __name__ == "__main__":
    # Generates macro view for whole chromosome + micro view for 1.0 Mb to 1.5 Mb locus
    generate_multiscale_plot(micro_start_mb=1.0, micro_end_mb=1.5)
