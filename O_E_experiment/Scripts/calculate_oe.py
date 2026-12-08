import pandas as pd
import numpy as np
import os

# Paths
NUC_FILE = "../Output/windows_nuc.txt"
GC_OUT = "../Output/chr1_GC_content.bedgraph"
OE_OUT = "../Output/chr1_CpG_OE.bedgraph"

# 1. Load the vetted bedtools output
# bedtools includes a header line starting with '#'. 
df = pd.read_csv(NUC_FILE, sep='\t')

# 2. Dynamically identify columns (makes this script agnostic to the bedtools version)
df.rename(columns={df.columns[0]: 'chrom', df.columns[1]: 'start', df.columns[2]: 'end'}, inplace=True)

col_c = [c for c in df.columns if 'num_C' in c][0]
col_g = [c for c in df.columns if 'num_G' in c][0]
col_gc_pct = [c for c in df.columns if 'pct_gc' in c][0]
col_len = [c for c in df.columns if 'seq_len' in c][0]
col_cg = df.columns[-1] # The -pattern CG count is always appended as the last column

# 3. Calculate Expected CpGs and the O/E Ratio
# Expected = (count_C * count_G) / window_length
expected_cg = (df[col_c] * df[col_g]) / df[col_len]

# O/E = Observed (col_cg) / Expected. 
# We use np.where to safely output 0.0 where Expected is 0 (e.g., N-masked sequences)
df['CpG_OE'] = np.where(expected_cg > 0, df[col_cg] / expected_cg, 0.0)

# Filter out completely empty/N-masked windows to save file size
df_valid = df[df[col_len] > 0]

# 4. Export BedGraphs for IGV / UCSC Genome Browser
with open(GC_OUT, 'w') as f:
    f.write("track type=bedGraph name='GC_Content' description='bedtools GC% (500bp)'\n")
df_valid.to_csv(GC_OUT, sep='\t', columns=['chrom', 'start', 'end', col_gc_pct], 
                header=False, index=False, mode='a')

with open(OE_OUT, 'w') as f:
    f.write("track type=bedGraph name='CpG_OE' description='bedtools CpG O/E (500bp)'\n")
df_valid.to_csv(OE_OUT, sep='\t', columns=['chrom', 'start', 'end', 'CpG_OE'], 
                header=False, index=False, float_format='%.4f', mode='a')
