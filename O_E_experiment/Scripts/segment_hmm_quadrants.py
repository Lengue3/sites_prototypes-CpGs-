import os
import time
import numpy as np
import pandas as pd
from scipy.stats import multivariate_normal

# Relative Paths
INPUT_NUC = "../Output/windows_nuc.txt"
OUTPUT_DIR = "../Output/Four_Quadrant_Segmentation"
os.makedirs(OUTPUT_DIR, exist_ok=True)

OUT_BED = os.path.join(OUTPUT_DIR, "chr1_quadrants_hmm.bed")

# State Definitions & Bivariate Centroids [GC_fraction, CpG_OE]
STATE_NAMES = {
    0: "Genomic_Desert_Bulk",
    1: "Extreme_Decay_HighGC",
    2: "Protected_CpG_Islands",
    3: "AT_Rich_Spikes_LowGC"
}

CENTROIDS = np.array([
    [0.38, 0.22],  # State 0: Desert
    [0.56, 0.25],  # State 1: High-GC Decay
    [0.64, 0.85],  # State 2: Protected CpG Islands
    [0.38, 0.85]   # State 3: AT-Rich Spikes
])

COVARIANCES = [
    np.diag([0.005, 0.02]),  # Desert
    np.diag([0.005, 0.02]),  # High-GC Decay
    np.diag([0.008, 0.05]),  # Protected CpG Islands
    np.diag([0.005, 0.05])   # AT-Rich Spikes
]

def load_and_prep_data(nuc_path):
    """Loads windows_nuc.txt and derives GC fraction and CpG O/E ratio."""
    t0 = time.time()
    print(f"Loading window dataset from {nuc_path}...")
    df = pd.read_csv(nuc_path, sep='\t')
    df.rename(columns={df.columns[0]: 'chrom', df.columns[1]: 'start', df.columns[2]: 'end'}, inplace=True)
    
    # Isolate Chromosome 1
    chr1_target = 'chr1' if 'chr1' in df['chrom'].values else ('1' if '1' in df['chrom'].values else df['chrom'].iloc[0])
    df = df[df['chrom'] == chr1_target].copy()
    df = df.sort_values('start').reset_index(drop=True)

    col_c = [c for c in df.columns if 'num_C' in c][0]
    col_g = [c for c in df.columns if 'num_G' in c][0]
    col_gc_pct = [c for c in df.columns if 'pct_gc' in c][0]
    col_len = [c for c in df.columns if 'seq_len' in c][0]
    col_cg = df.columns[-1]

    # Compute CpG O/E Ratio & GC Fraction
    expected_cg = (df[col_c] * df[col_g]) / df[col_len]
    df['cpg_oe'] = np.where(expected_cg > 0, df[col_cg] / expected_cg, 0.0)
    df['gc_frac'] = df[col_gc_pct]

    print(f"Loaded {len(df):,} windows for {chr1_target} in {time.time() - t0:.2f}s.")
    return df

def build_transition_matrix(self_prob=0.9999, num_states=4):
    """Creates a transition matrix favoring spatial domain persistence."""
    off_diag = (1.0 - self_prob) / (num_states - 1)
    A = np.full((num_states, num_states), off_diag)
    np.fill_diagonal(A, self_prob)
    return A

def viterbi_decode(obs_metrics, trans_matrix, centroids, covariances):
    """Executes Viterbi dynamic programming to decode optimal state path."""
    t0 = time.time()
    N = len(obs_metrics)
    K = len(centroids)
    
    print("Computing bivariate emission log-likelihoods...")
    log_emiss = np.zeros((N, K))
    for k in range(K):
        log_emiss[:, k] = multivariate_normal.logpdf(
            obs_metrics, 
            mean=centroids[k], 
            cov=covariances[k]
        )

    log_trans = np.log(trans_matrix)
    
    viterbi = np.zeros((N, K))
    backpointer = np.zeros((N, K), dtype=np.int32)
    viterbi[0] = np.log(1.0 / K) + log_emiss[0]

    print(f"Decoding Viterbi path across {N:,} windows...")
    for t in range(1, N):
        prev_matrix = viterbi[t - 1, :, None] + log_trans
        backpointer[t] = np.argmax(prev_matrix, axis=0)
        viterbi[t] = np.max(prev_matrix, axis=0) + log_emiss[t]

    best_path = np.zeros(N, dtype=np.int32)
    best_path[-1] = np.argmax(viterbi[-1])
    for t in range(N - 2, -1, -1):
        best_path[t] = backpointer[t + 1, best_path[t + 1]]

    print(f"Viterbi decoding finished in {time.time() - t0:.2f}s.")
    return best_path

def merge_hmm_states_fast(df_windows, best_path):
    """Fast NumPy-native merging of contiguous identical HMM state windows."""
    t0 = time.time()
    print("Merging contiguous states into BED regions...")
    
    state_names = [STATE_NAMES[s] for s in best_path]
    chroms = df_windows['chrom'].values
    starts = df_windows['start'].values
    
    # Calculate step size
    step_size = int(np.min(np.diff(starts))) if len(starts) > 1 else 50

    bed_rows = []
    curr_chrom = chroms[0]
    curr_state = state_names[0]
    curr_start = starts[0]
    curr_end = starts[0] + step_size

    # Fast iteration over zip iterator (100x faster than df.iloc)
    for next_chrom, next_start, next_state in zip(chroms[1:], starts[1:], state_names[1:]):
        if next_start == curr_end and next_state == curr_state and next_chrom == curr_chrom:
            curr_end = next_start + step_size
        else:
            bed_rows.append((curr_chrom, curr_start, curr_end, curr_state, curr_end - curr_start))
            curr_chrom = next_chrom
            curr_state = next_state
            curr_start = next_start
            curr_end = next_start + step_size

    bed_rows.append((curr_chrom, curr_start, curr_end, curr_state, curr_end - curr_start))

    df_bed = pd.DataFrame(bed_rows, columns=['chrom', 'chromStart', 'chromEnd', 'name', 'length'])
    print(f"Merged {len(df_windows):,} windows into {len(df_bed):,} regions in {time.time() - t0:.2f}s.")
    return df_bed

def run_hmm_segmentation():
    start_total = time.time()
    df_windows = load_and_prep_data(INPUT_NUC)
    
    obs_metrics = df_windows[['gc_frac', 'cpg_oe']].values
    trans_matrix = build_transition_matrix(self_prob=0.9999, num_states=4)
    best_path = viterbi_decode(obs_metrics, trans_matrix, CENTROIDS, COVARIANCES)
    
    df_bed = merge_hmm_states_fast(df_windows, best_path)
    df_bed.to_csv(OUT_BED, sep='\t', index=False, header=False)
    
    print(f"\nPipeline finished successfully in {time.time() - start_total:.2f}s!")
    print(f"HMM segmentation saved to: {OUT_BED}")

if __name__ == "__main__":
    run_hmm_segmentation()
