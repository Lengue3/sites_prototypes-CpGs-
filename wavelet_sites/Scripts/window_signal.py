#!/usr/bin/env python3
import os
import sys
import time
import numpy as np

# Hardcoded Linux FASTA Path
DEFAULT_FASTA_PATH = "/home/pablen_unix/CRG/sites_prototypes/Input/chr1.fa"

# Lookup table: True for unambiguous bases (A, C, G, T)
_ACGT_LUT = np.zeros(256, dtype=bool)
_ACGT_LUT[[ord(c) for c in "ACGT"]] = True


def _window_overlaps_runs(win_starts, win_ends, run_starts, run_ends):
    """
    For each half-open window [s, e), True if it overlaps at least one of the
    sorted, disjoint half-open runs [rs, re).
    """
    if len(run_starts) == 0:
        return np.zeros(len(win_starts), dtype=bool)
    k = np.searchsorted(run_starts, win_ends, side='left')  # runs starting before window end
    last_end = np.where(k > 0, run_ends[np.maximum(k - 1, 0)], -1)
    return last_end > win_starts


def generate_cpg_sliding_signal(
    fasta_path=DEFAULT_FASTA_PATH,
    window_size=300,
    step_size=10,
    swt_levels=6,
    output_dir="Results/Signal_Data"
):
    """
    Parses a single-chromosome FASTA file and generates a continuous 1D CpG O/E ratio
    signal y[n] using a sliding window. Pads the length to be divisible by
    2^swt_levels for Stationary Wavelet Transform (SWT) compatibility.

    Also saves a metadata bundle (true sequence length, window/step, number of
    unpadded bins, and a per-bin validity mask marking windows that contain
    non-ACGT bases such as assembly gaps) so downstream steps can undo the
    padding, convert bins back to bp, and ignore assembly gaps.
    """
    start_time = time.time()
    os.makedirs(output_dir, exist_ok=True)

    # 1. Parse FASTA Sequence (bytes: ~4x less RAM than building str copies)
    print(f"Loading FASTA file: {fasta_path}...")
    sequence_chunks = []
    chrom_name = "chrom"
    n_records = 0

    with open(fasta_path, 'rb') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(b'>'):
                n_records += 1
                if n_records > 1:
                    raise ValueError(
                        "FASTA has more than one record; concatenating them would corrupt "
                        "coordinates. Provide one chromosome per file."
                    )
                chrom_name = line[1:].split()[0].decode()
            else:
                sequence_chunks.append(line)

    seq = b"".join(sequence_chunks).upper()
    del sequence_chunks
    arr = np.frombuffer(seq, dtype=np.uint8)
    seq_len = int(arr.size)
    print(f"Loaded '{chrom_name}' | Total Sequence Length: {seq_len:,} bp")

    # 2. Extract CpG 0-based coordinates (position of the C of each CG)
    print("Finding all CpG positions...")
    cpg_pos = np.flatnonzero((arr[:-1] == ord('C')) & (arr[1:] == ord('G'))).astype(np.int32)
    n_cpgs = len(cpg_pos)
    print(f"Found {n_cpgs:,} CpG sites.")

    # 2b. Compute Cumulative Sums for C and G frequencies
    print("Computing cumulative C and G frequencies for O/E calculation...")
    c_cum = np.pad(np.cumsum(arr == ord('C'), dtype=np.int32), (1, 0))
    g_cum = np.pad(np.cumsum(arr == ord('G'), dtype=np.int32), (1, 0))

    # 2c. Runs of non-ACGT bases (assembly gaps), as half-open [start, end)
    amb = ~_ACGT_LUT[arr]
    edges = np.diff(np.concatenate((np.zeros(1, np.int8), amb.view(np.int8), np.zeros(1, np.int8))))
    amb_starts = np.flatnonzero(edges == 1)
    amb_ends = np.flatnonzero(edges == -1)
    del amb, edges, arr, seq  # Free chromosome byte memory

    # 3. Generate Sliding Window Start & End Bounds (half-open [start, end))
    print(f"Computing sliding window bounds (Window: {window_size} bp, Step: {step_size} bp)...")
    starts = np.arange(0, seq_len - window_size + 1, step_size, dtype=np.int32)
    ends = starts + window_size

    # 4. Fast Vectorized CpG Counts & Base Counts per Window
    left_idx = np.searchsorted(cpg_pos, starts, side='left')
    right_idx = np.searchsorted(cpg_pos, ends - 1, side='left')
    n_cpg = (right_idx - left_idx).astype(np.float32)

    n_c = (c_cum[ends] - c_cum[starts]).astype(np.float32)
    n_g = (g_cum[ends] - g_cum[starts]).astype(np.float32)
    del c_cum, g_cum  # Free cumulative count arrays

    # 4b. Calculate CpG Observed / Expected Ratio
    # CpG_O/E = (N_CpG * Window_Size) / (N_C * N_G)
    print("Calculating CpG O/E ratio signal...")
    denom = n_c * n_g
    y_signal = np.zeros_like(n_cpg, dtype=np.float32)
    np.divide(n_cpg * float(window_size), denom, out=y_signal, where=(denom > 0.0))

    # 4c. Validity mask: window contains no non-ACGT base
    valid = ~_window_overlaps_runs(starts, ends, amb_starts, amb_ends)
    n_bins = len(y_signal)
    print(f"Windows overlapping assembly gaps / ambiguous bases: {int((~valid).sum()):,} of {n_bins:,}")

    # 5. Pad Signal Length for SWT Dyadic Requirement (Divisible by 2^swt_levels)
    required_modulus = 2 ** swt_levels
    remainder = n_bins % required_modulus

    if remainder != 0:
        pad_len = required_modulus - remainder
        y_signal = np.pad(y_signal, (0, pad_len), mode='constant', constant_values=0.0)
        print(f"Padded signal from {n_bins:,} to {len(y_signal):,} bins (divisible by 2^{swt_levels} = {required_modulus}).")

    # 6. Save Processed Signal and Metadata Arrays
    tag = f"w{window_size}_s{step_size}_oe"
    out_signal_path = os.path.join(output_dir, f"{chrom_name}_signal_{tag}.npy")
    out_pos_path = os.path.join(output_dir, f"{chrom_name}_starts_{tag}.npy")
    out_meta_path = os.path.join(output_dir, f"{chrom_name}_meta_{tag}.npz")

    np.save(out_signal_path, y_signal)
    np.save(out_pos_path, starts)
    np.savez_compressed(
        out_meta_path,
        seq_len=seq_len,
        window_size=window_size,
        step_size=step_size,
        n_bins=n_bins,
        valid=valid,
        metric="CpG_OE"
    )

    elapsed = time.time() - start_time
    print(f"\nSuccessfully saved 1D CpG O/E signal array to: {out_signal_path}")
    print(f"Metadata saved to: {out_meta_path}")
    print(f"Signal Array Shape: {y_signal.shape} | Execution Time: {elapsed:.2f} seconds")

    return y_signal, starts, chrom_name


if __name__ == "__main__":
    fasta_input = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_FASTA_PATH
    generate_cpg_sliding_signal(fasta_input)
