import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Directories
INPUT_DIR = "../Output"
OUTPUT_DIR = "../Output/Four_Quadrant_Segmentation"
os.makedirs(OUTPUT_DIR, exist_ok=True)

NUC_FILE = os.path.join(INPUT_DIR, "windows_nuc.txt")
OUT_BED = os.path.join(OUTPUT_DIR, "chr1_quadrants.bed")
OUT_PLOT = os.path.join(OUTPUT_DIR, "chr1_quadrant_coverage.png")

# Quadrant Threshold Definitions
GC_CUTOFF = 0.50
OE_CUTOFF = 0.60

def assign_quadrant(gc, oe):
    """Categorizes local genomic signal into 1 of 4 quadrants."""
    if gc >= GC_CUTOFF and oe >= OE_CUTOFF:
        return "Protected_CpG_Islands"       # High GC, High O/E
    elif gc >= GC_CUTOFF and oe < OE_CUTOFF:
        return "Extreme_Decay_HighGC"        # High GC, Low O/E
    elif gc < GC_CUTOFF and oe < OE_CUTOFF:
        return "Genomic_Desert_Bulk"         # Low GC, Low O/E
    else:
        return "AT_Rich_Spikes_LowGC"        # Low GC, High O/E

def run_four_quadrant_segmentation():
    # 1. Load Data and Isolate Chromosome 1
    print(f"Loading window counts from {NUC_FILE}...")
    df = pd.read_csv(NUC_FILE, sep='\t')
    df.rename(columns={df.columns[0]: 'chrom', df.columns[1]: 'start', df.columns[2]: 'end'}, inplace=True)
    
    chr1_target = 'chr1' if 'chr1' in df['chrom'].values else ('1' if '1' in df['chrom'].values else df['chrom'].iloc[0])
    df = df[df['chrom'] == chr1_target].copy()
    df = df.sort_values('start').reset_index(drop=True)

    col_c = [c for c in df.columns if 'num_C' in c][0]
    col_g = [c for c in df.columns if 'num_G' in c][0]
    col_gc_pct = [c for c in df.columns if 'pct_gc' in c][0]
    col_len = [c for c in df.columns if 'seq_len' in c][0]
    col_cg = df.columns[-1]

    # Calculate CpG O/E Ratio
    expected_cg = (df[col_c] * df[col_g]) / df[col_len]
    df['cpg_oe'] = np.where(expected_cg > 0, df[col_cg] / expected_cg, 0.0)

    # 2. Assign Quadrant State to Each Step
    print("Classifying window states into 4 genomic domains...")
    df['quadrant'] = [
        assign_quadrant(gc, oe) 
        for gc, oe in zip(df[col_gc_pct], df['cpg_oe'])
    ]

    # Detect step resolution (50 bp)
    step_sizes = df['start'].diff().dropna()
    step_size = int(step_sizes[step_sizes > 0].min()) if not step_sizes.empty else 50

    # 3. Dynamic Region Merging (Construct Contiguous Non-Overlapping BED Intervals)
    print("Merging contiguous steps into variable-length genomic BED regions...")
    starts = df['start'].values
    quadrants = df['quadrant'].values
    
    bed_regions = []
    curr_start = starts[0]
    curr_state = quadrants[0]
    curr_end = starts[0] + step_size
    
    for i in range(1, len(df)):
        next_start = starts[i]
        next_state = quadrants[i]
        
        # Merge if adjacent step and same quadrant category
        if next_start == curr_end and next_state == curr_state:
            curr_end = next_start + step_size
        else:
            # Save completed region
            region_len = curr_end - curr_start
            bed_regions.append((chr1_target, curr_start, curr_end, curr_state, region_len))
            
            # Reset trackers
            curr_start = next_start
            curr_end = next_start + step_size
            curr_state = next_state
            
    # Final region
    region_len = curr_end - curr_start
    bed_regions.append((chr1_target, curr_start, curr_end, curr_state, region_len))

    df_bed = pd.DataFrame(bed_regions, columns=['chrom', 'chromStart', 'chromEnd', 'name', 'length'])
    
    # Export to BED file
    df_bed.to_csv(OUT_BED, sep='\t', header=False, index=False)
    print(f"Exported {len(df_bed):,} contiguous genomic regions to BED file: {OUT_BED}")

    # 4. Summary Statistics & Coverage Calculation
    summary = df_bed.groupby('name')['length'].agg(['sum', 'count']).reset_index()
    summary['mb_covered'] = summary['sum'] / 1e6
    total_bp = df_bed['length'].sum()
    summary['pct_coverage'] = (summary['sum'] / total_bp) * 100
    
    # Sort for consistent display
    order = ["Genomic_Desert_Bulk", "Extreme_Decay_HighGC", "Protected_CpG_Islands", "AT_Rich_Spikes_LowGC"]
    summary['name'] = pd.Categorical(summary['name'], categories=order, ordered=True)
    summary = summary.sort_values('name').reset_index(drop=True)

    print("\n--- Chromosome 1 Genomic Coverage Summary ---")
    for _, row in summary.iterrows():
        print(f" - {row['name']:<22}: {row['mb_covered']:6.2f} Mb ({row['pct_coverage']:5.2f}%) [{row['count']:,} regions]")

    # 5. Render Visualization Plot
    print("\nGenerating genomic coverage visualization...")
    fig, ax = plt.subplots(figsize=(10, 6))

    colors = {
        "Genomic_Desert_Bulk": "#7f7f7f",       # Gray
        "Extreme_Decay_HighGC": "#1f77b4",      # Blue
        "Protected_CpG_Islands": "#2ca02c",     # Green
        "AT_Rich_Spikes_LowGC": "#d62728"       # Red
    }
    
    bar_colors = [colors[cat] for cat in summary['name']]
    labels = [cat.replace('_', ' ') for cat in summary['name']]

    bars = ax.bar(labels, summary['pct_coverage'], color=bar_colors, edgecolor='black', alpha=0.85, width=0.55)

    # Annotate bar percentages and megabases
    for bar, (_, row) in zip(bars, summary.iterrows()):
        yval = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0, 
            yval + 1.0, 
            f"{yval:.2f}%\n({row['mb_covered']:.1f} Mb)", 
            ha='center', 
            va='bottom', 
            fontsize=9.5, 
            fontweight='bold'
        )

    ax.set_title('Chromosome 1: Genomic Breakdown Across 4 Signal Quadrants', fontsize=12, fontweight='bold')
    ax.set_ylabel('Genome Coverage Percentage (%)', fontsize=11, fontweight='bold')
    ax.set_ylim(0, max(summary['pct_coverage']) * 1.18)
    ax.grid(axis='y', linestyle='--', alpha=0.3)
    
    plt.xticks(rotation=15, ha='right', fontsize=10, fontweight='bold')
    plt.tight_layout()
    plt.savefig(OUT_PLOT, dpi=300)
    print(f"Coverage plot saved to: {OUT_PLOT}")

if __name__ == "__main__":
    run_four_quadrant_segmentation()
