#!/usr/bin/env python3
import os
import sys
import time
import glob
import numpy as np
import pywt

DEFAULT_SIGNAL_DIR = "Results/Signal_Data"
DEFAULT_OUTPUT_DIR = "Results/Wavelet_Data"


def get_latest_signal_file(signal_dir=DEFAULT_SIGNAL_DIR):
    """Finds the most recently modified *signal*.npy file in signal_dir."""
    signal_files = glob.glob(os.path.join(signal_dir, "*signal*.npy"))
    if not signal_files:
        raise FileNotFoundError(
            f"No '*signal*.npy' files found in '{signal_dir}'. Run window_signal.py first."
        )
    return max(signal_files, key=os.path.getmtime)


def _meta_path_for(signal_npy_path):
    """chr1_signal_w100_s10.npy -> chr1_meta_w100_s10.npz (written by window_signal.py)."""
    d, name = os.path.split(signal_npy_path)
    if '_signal_' not in name:
        raise ValueError(f"Cannot infer metadata file from '{name}' (expected '*_signal_*.npy').")
    return os.path.join(d, name.replace('_signal_', '_meta_').replace('.npy', '.npz'))


def _reconstruct_track(coeffs, wavelet, detail_idx=(), use_approx=False):
    """
    Inverse SWT of a selected subset of coefficients (all others zeroed).
    Builds only one zero-filled coefficient list at a time to limit peak RAM.
    """
    track = []
    for i, (cA, cD) in enumerate(coeffs):
        a = cA if (use_approx and i == 0) else np.zeros_like(cA)
        d = cD if i in detail_idx else np.zeros_like(cD)
        track.append((a, d))
    out = pywt.iswt(track, wavelet=wavelet).astype(np.float32)
    del track
    return out


def run_swt_decomposition(
    signal_npy_path=None,
    wavelet='coif4',
    levels=6,
    output_dir=DEFAULT_OUTPUT_DIR
):
    """
    Loads continuous CpG signal array y[n] and applies Stationary Wavelet Transform (SWT).
    Calculates scale energies (E_fine, E_med) and extracts reconstructed spatial
    Peak, Hill, and Desert tracks via Inverse SWT (ISWT).
    """
    start_time = time.time()
    os.makedirs(output_dir, exist_ok=True)

    if signal_npy_path is None:
        signal_npy_path = get_latest_signal_file()

    print(f"Loading 1D signal array: {signal_npy_path}...")
    y_signal = np.load(signal_npy_path)
    base_filename = os.path.basename(signal_npy_path).replace(".npy", "")

    meta_path = _meta_path_for(signal_npy_path)
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"Metadata file '{meta_path}' not found. Re-run window_signal.py.")
    meta = np.load(meta_path)
    n_bins = int(meta['n_bins'])
    if len(y_signal) < n_bins:
        raise ValueError("Signal is shorter than the n_bins recorded in the metadata file.")

    # 1. Enforce Array Length Divisibility for pywt.swt (N % 2^levels == 0)
    required_modulus = 2 ** levels
    remainder = len(y_signal) % required_modulus

    if remainder != 0:
        pad_len = required_modulus - remainder
        y_signal = np.pad(y_signal, (0, pad_len), mode='constant', constant_values=0.0)
        print(f"Safety padded array to {len(y_signal):,} elements (divisible by {required_modulus}).")

    print(f"Signal Length: {len(y_signal):,} bins ({n_bins:,} real) | Wavelet: '{wavelet}' | Levels: {levels}")

    # 2. Multi-level Stationary Wavelet Transform
    # pywt.swt returns: [(cA6, cD6), (cA5, cD5), (cA4, cD4), (cA3, cD3), (cA2, cD2), (cA1, cD1)]
    print("Executing Stationary Wavelet Transform (SWT)...")
    coeffs = pywt.swt(y_signal, wavelet=wavelet, level=levels)
    del y_signal

    # Extract detail coefficients D1..D6 and final approximation A6
    cA6, cD6 = coeffs[0]
    cD5 = coeffs[1][1]
    cD4 = coeffs[2][1]
    cD3 = coeffs[3][1]
    cD2 = coeffs[4][1]
    cD1 = coeffs[5][1]

    print("SWT complete. Computing local scale energy profiles...")

    # 3. Local Scale Energy Profiles
    # Fine Scale Energy (D1-D3) -> Peaks / Islands
    E_fine = (cD1**2 + cD2**2 + cD3**2).astype(np.float32)
    #cDI**2

    # Medium Scale Energy (D4-D6) -> Hills / Shores / Repetitive
    E_med = (cD4**2 + cD5**2 + cD6**2).astype(np.float32)

    # Coarse Scale Baseline (A6) -> Deserts
    A6_baseline = cA6.astype(np.float32)
    del cA6, cD6, cD5, cD4, cD3, cD2, cD1

    # 4. Inverse SWT Reconstruction of Isolated Feature Tracks
    print("Reconstructing feature tracks via Inverse SWT (ISWT)...")

    # Track 1: Reconstructed Peaks (Fine details D1-D3 -> list indices 3, 4, 5)
    rec_peaks = _reconstruct_track(coeffs, wavelet, detail_idx=(3, 4, 5))

    # Track 2: Reconstructed Hills (Medium details D4-D6 -> list indices 0, 1, 2)
    rec_hills = _reconstruct_track(coeffs, wavelet, detail_idx=(0, 1, 2))

    # Track 3: Reconstructed Deserts (Approximation A6 only)
    rec_deserts = _reconstruct_track(coeffs, wavelet, use_approx=True)
    del coeffs

    # 5. Truncate padding and save Compressed Output Bundle (.npz)
    out_dict = {
        'E_fine': E_fine[:n_bins],
        'E_med': E_med[:n_bins],
        'A6_baseline': A6_baseline[:n_bins],
        'rec_peaks': rec_peaks[:n_bins],
        'rec_hills': rec_hills[:n_bins],
        'rec_deserts': rec_deserts[:n_bins],
        'valid': meta['valid'][:n_bins],
        'seq_len': meta['seq_len'],
        'window_size': meta['window_size'],
        'step_size': meta['step_size'],
    }

    out_path = os.path.join(output_dir, f"{base_filename}_wavelet.npz")
    np.savez_compressed(out_path, **out_dict)

    elapsed = time.time() - start_time
    print(f"\nSuccessfully saved compressed wavelet tracks to: {out_path}")
    print(f"Execution Time: {elapsed:.2f} seconds")

    return out_path


if __name__ == "__main__":
    signal_input = sys.argv[1] if len(sys.argv) > 1 else None
    run_swt_decomposition(signal_input)