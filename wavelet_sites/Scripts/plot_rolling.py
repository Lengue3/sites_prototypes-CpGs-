#!/usr/bin/env python3
import os
import numpy as np
import matplotlib.pyplot as plt

# 1. Load your generated signal
signal_path = "Results/Signal_Data/chr1_signal_w100_s10_oe.npy"
if not os.path.exists(signal_path):
    raise FileNotFoundError(f"Cannot find {signal_path}. Run window_signal.py first.")

signal = np.load(signal_path)

# 2. Select a 100 kb genomic window to visualize (e.g., 20.0 Mb to 20.1 Mb)
start_bp = 20_000_000
end_bp   = 20_100_000
step_size = 10

start_bin = start_bp // step_size
end_bin   = end_bp // step_size

sub_signal = signal[start_bin:end_bin]
x_kb = np.arange(start_bp, end_bp, step_size) / 1000  # genomic coords in kb

# 3. Compute Rolling Averages
roll_200bp  = np.convolve(sub_signal, np.ones(20)/20, mode='same')
roll_500bp  = np.convolve(sub_signal, np.ones(50)/50, mode='same')
roll_1000bp = np.convolve(sub_signal, np.ones(100)/100, mode='same')

# 4. Plot
plt.figure(figsize=(14, 6))
plt.plot(x_kb, sub_signal, color='gray', alpha=0.3, label='Raw 100bp CpG O/E')
plt.plot(x_kb, roll_200bp, color='darkorange', alpha=0.8, label='Rolling Avg (200 bp)')
plt.plot(x_kb, roll_500bp, color='crimson', linewidth=1.5, label='Rolling Avg (500 bp)')
plt.plot(x_kb, roll_1000bp, color='navy', linewidth=2.0, label='Rolling Avg (1,000 bp)')

# Add standard CpG Island O/E threshold line
plt.axhline(0.65, color='green', linestyle='--', linewidth=1.2, label='CpG Island Cutoff (O/E = 0.65)')

plt.title(f'Chromosome 1 CpG O/E Ratio Signal ({start_bp:,} - {end_bp:,} bp)', fontsize=13, fontweight='bold')
plt.xlabel('Genomic Position (kb)')
plt.ylabel('CpG Observed / Expected Ratio (O/E)')
plt.legend(loc='upper right')
plt.grid(True, linestyle=':', alpha=0.6)
plt.tight_layout()

out_plot = "chr1_rolling_average_inspection_oe.png"
plt.savefig(out_plot, dpi=300)
print(f"Plot saved successfully to {out_plot}")
