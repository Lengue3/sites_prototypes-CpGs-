#!/usr/bin/env python3
import os
import sys
import glob
import time
import numpy as np
import pandas as pd

DEFAULT_WAVELET_DIR = "Results/Wavelet_Data"
DEFAULT_OUTPUT_DIR = "Results/BED_Features"

# Integer codes for the partition map
DESERT, HILL, PEAK, GAP = 0, 1, 2, 3
FTYPE_NAMES = np.array(["CpG_Desert", "CpG_Hill", "CpG_Peak", "CpG_Gap"])
FTYPE_SCORES = np.array([100, 500, 1000, 0])


def get_latest_wavelet_file(wavelet_dir=DEFAULT_WAVELET_DIR):
    """Finds the most recently modified *.npz file in wavelet_dir."""
    wavelet_files = glob.glob(os.path.join(wavelet_dir, "*.npz"))
    if not wavelet_files:
        raise FileNotFoundError(
            f"No wavelet '.npz' files found in '{wavelet_dir}'. Run wavelet.py first."
        )
    return max(wavelet_files, key=os.path.getmtime)


def estimate_mad_sigma(signal):
    """
    Donoho-Johnstone Median Absolute Deviation (MAD) noise scale estimator.
    Calculates background noise standard deviation (sigma) robust to outliers.
    """
    return np.median(np.abs(signal - np.median(signal))) / 0.6745


def merge_contiguous_intervals(binary_mask, step_size=10, min_bp=150, max_gap_bp=100):
    """
    Merges contiguous positive mask regions, fills internal gaps of up to max_gap_bp,
    and filters out micro-intervals shorter than min_bp (measured as bins * step_size).
    Returns a list of (first_bin, last_bin) pairs, last_bin inclusive.
    """
    max_gap_bins = max_gap_bp // step_size
    min_bins = min_bp // step_size

    m = np.asarray(binary_mask, dtype=bool)
    if not m.any():
        return []

    # Runs of True: start (inclusive) and end (inclusive)
    d = np.diff(np.concatenate((np.zeros(1, np.int8), m.astype(np.int8), np.zeros(1, np.int8))))
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1) - 1

    # Fill internal gaps <= max_gap_bins by merging neighbouring runs
    gaps = starts[1:] - ends[:-1] - 1
    keep_open = gaps > max_gap_bins
    starts = np.concatenate(([starts[0]], starts[1:][keep_open]))
    ends = np.concatenate((ends[:-1][keep_open], [ends[-1]]))

    # Length filter
    ok = (ends - starts + 1) >= min_bins
    return [(int(s), int(e)) for s, e in zip(starts[ok], ends[ok])]


def segment_and_export_bed(
    wavelet_npz_path=None,
    output_dir=DEFAULT_OUTPUT_DIR
):
    start_time = time.time()
    os.makedirs(output_dir, exist_ok=True)

    if wavelet_npz_path is None:
        wavelet_npz_path = get_latest_wavelet_file()

    print(f"Loading reconstructed wavelet tracks: {wavelet_npz_path}...")
    npz_data = np.load(wavelet_npz_path)
    rec_peaks = npz_data['rec_peaks']
    rec_hills = npz_data['rec_hills']
    valid = npz_data['valid'].astype(bool)
    step_size = int(npz_data['step_size'])
    window_size = int(npz_data['window_size'])
    seq_len = int(npz_data['seq_len'])
    n_bins = len(rec_peaks)

    base_name = os.path.basename(wavelet_npz_path).split('_signal_')[0]

    # 1. Estimate Background Noise Floor (sigma) on gap-free bins
    sigma_peak = estimate_mad_sigma(rec_peaks[valid])
    sigma_hill = estimate_mad_sigma(rec_hills[valid])

    # Threshold Multipliers
    peak_thresh = 1.0 * sigma_peak
    hill_thresh = 0.6 * sigma_hill

    print(f"Noise Estimation for {base_name}:")
    print(f" - Peak Threshold (3.0x sigma) : {peak_thresh:.4f}")
    print(f" - Hill Threshold (2.0x sigma) : {hill_thresh:.4f}")

    # 2. Call Peaks (Fine detail CpG Islands)
    # Takai & Jones length criterion: min_bp = 500 excludes short ~300 bp Alu repeats
    peak_mask = (rec_peaks >= peak_thresh) & valid
    peak_intervals = merge_contiguous_intervals(
        peak_mask, 
        step_size=step_size, 
        min_bp=500, 
        max_gap_bp=150
    )

    # 3. Call Hills (Medium detail shores/TEs outside of FINAL peak calls)
    peak_final = np.zeros(n_bins, dtype=bool)
    for s, e in peak_intervals:
        peak_final[s:e + 1] = True

    hill_mask = (rec_hills >= hill_thresh) & (~peak_final) & valid
    hill_intervals = merge_contiguous_intervals(
        hill_mask, 
        step_size=step_size, 
        min_bp=100, 
        max_gap_bp=100
    )

    # 4. Construct Final Non-Overlapping Genome Partition Map
    label_map = np.full(n_bins, DESERT, dtype=np.int8)

    # Apply Hills first, then overwrite with Peaks (Peaks take precedence)
    for s, e in hill_intervals:
        label_map[s:e + 1] = HILL
    for s, e in peak_intervals:
        label_map[s:e + 1] = PEAK
    # Exclude assembly gaps
    label_map[~valid] = GAP

    # 5. Build Continuous Non-Overlapping BED Records
    print("Generating non-overlapping BED features...")
    change_points = np.flatnonzero(label_map[:-1] != label_map[1:])
    run_starts = np.concatenate(([0], change_points + 1))
    run_ends = np.concatenate((change_points, [n_bins - 1]))

    offset = (window_size - step_size) // 2
    g_start = run_starts * step_size + offset
    g_end = (run_ends + 1) * step_size + offset
    g_start[0] = 0
    g_end[-1] = seq_len
    g_end = np.minimum(g_end, seq_len)

    ftype = label_map[run_starts]
    df_bed = pd.DataFrame({
        'chrom': base_name,
        'chromStart': g_start.astype(np.int64),
        'chromEnd': g_end.astype(np.int64),
        'name': FTYPE_NAMES[ftype],
        'score': FTYPE_SCORES[ftype],
        'strand': '.'
    })

    # 6. Export BED Files
    out_all_bed = os.path.join(output_dir, f"{base_name}_cpg_all_features.bed")
    out_peaks_bed = os.path.join(output_dir, f"{base_name}_cpg_peaks.bed")
    out_hills_bed = os.path.join(output_dir, f"{base_name}_cpg_hills.bed")
    out_deserts_bed = os.path.join(output_dir, f"{base_name}_cpg_deserts.bed")

    df_bed.to_csv(out_all_bed, sep='\t', header=False, index=False)
    df_bed[df_bed['name'] == 'CpG_Peak'].to_csv(out_peaks_bed, sep='\t', header=False, index=False)
    df_bed[df_bed['name'] == 'CpG_Hill'].to_csv(out_hills_bed, sep='\t', header=False, index=False)
    df_bed[df_bed['name'] == 'CpG_Desert'].to_csv(out_deserts_bed, sep='\t', header=False, index=False)

    elapsed = time.time() - start_time
    n_p = len(df_bed[df_bed['name'] == 'CpG_Peak'])
    n_h = len(df_bed[df_bed['name'] == 'CpG_Hill'])
    n_d = len(df_bed[df_bed['name'] == 'CpG_Desert'])
    n_g = len(df_bed[df_bed['name'] == 'CpG_Gap'])

    print("\n" + "=" * 55)
    print(f"BED FEATURE EXPORT SUMMARY: {base_name}")
    print("=" * 55)
    print(f" - CpG Peaks (Islands / Promoters) : {n_p:,}")
    print(f" - CpG Hills (Shores / Repetitive)  : {n_h:,}")
    print(f" - CpG Deserts (Heterochromatin)   : {n_d:,}")
    print(f" - Assembly gaps (excluded)        : {n_g:,}")
    print(f" - Master BED File Saved To        : {out_all_bed}")
    print(f"Execution Time: {elapsed:.2f} seconds")

    return out_all_bed


if __name__ == "__main__":
    wavelet_input = sys.argv[1] if len(sys.argv) > 1 else None
    segment_and_export_bed(wavelet_input)