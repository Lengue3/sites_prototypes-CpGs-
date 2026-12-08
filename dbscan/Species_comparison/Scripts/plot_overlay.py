cat << 'EOF' > Scripts/plot_overlays.py
#!/usr/bin/env python3
import os
import glob
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter

def generate_species_overlays(results_dir="Results"):
    csv_files = glob.glob(os.path.join(results_dir, "**", "*_all_chromosomes_sweep.csv"), recursive=True)
    
    for csv_path in csv_files:
        df = pd.read_csv(csv_path)
        species = df['species'].iloc[0]
        out_dir = os.path.dirname(csv_path)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        formatter = ScalarFormatter()
        formatter.set_scientific(False)

        # Plot each chromosome on shared axes
        for chrom, group in df.groupby('chromosome'):
            # Normalized decay (% of starting clusters)
            n_initial = group['n_clusters'].iloc[0]
            pct_remaining = (group['n_clusters'] / n_initial) * 100
            
            ax1.plot(group['eps_kb'], group['n_clusters'], label=f"Chr {chrom}", alpha=0.7, linewidth=1.2)
            ax2.plot(group['eps_kb'], pct_remaining, label=f"Chr {chrom}", alpha=0.7, linewidth=1.2)

        # Left Panel: Raw Count Decay (Absolute scale differences visible)
        ax1.set_title(f"{species}: Absolute Cluster Count Decay", fontsize=11, fontweight='bold')
        ax1.set_xlabel("Epsilon (kb) [Log Scale]", fontsize=10)
        ax1.set_ylabel("Total Number of Clusters (N)", fontsize=10)
        ax1.set_xscale('log')
        ax1.xaxis.set_major_formatter(formatter)
        ax1.grid(True, linestyle='--', alpha=0.5, which='both')

        # Right Panel: Normalized Decay (%)
        ax2.set_title(f"{species}: Normalized Cluster Decay (% of Total CpGs)", fontsize=11, fontweight='bold')
        ax2.set_xlabel("Epsilon (kb) [Log Scale]", fontsize=10)
        ax2.set_ylabel("Remaining Clusters (%)", fontsize=10)
        ax2.set_xscale('log')
        ax2.xaxis.set_major_formatter(formatter)
        ax2.grid(True, linestyle='--', alpha=0.5, which='both')
        ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8, ncol=2)

        plt.suptitle(f"{species} Genome-Wide CpG Decay Overlay Comparison", fontsize=14, y=0.98)
        plt.tight_layout()
        
        out_png = os.path.join(out_dir, f"{species}_genome_overlay_comparison.png")
        plt.savefig(out_png, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved species overlay plot to: {out_png}")

if __name__ == "__main__":
    generate_species_overlays()
EOF

python3 Scripts/plot_overlays.py
