#!/usr/bin/env python3
import os
import sys
import re
import gzip
import json
import argparse
import numpy as np

# Path resolution
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DBSCAN_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
PROJECT_ROOT = os.path.abspath(os.path.join(DBSCAN_DIR, ".."))

DEFAULT_INPUT_DIRS = [
    os.path.join(DBSCAN_DIR, "Inputs"),
    os.path.join(DBSCAN_DIR, "Input"),
    os.path.join(PROJECT_ROOT, "Input")
]
DEFAULT_ANNOT_DIR = os.path.join(DBSCAN_DIR, "Human_annotations")
DEFAULT_OUTPUT_DIR = os.path.join(DBSCAN_DIR, "Results", "Cluster_Decay")


def resolve_fasta(cli_fasta):
    if cli_fasta:
        return os.path.abspath(cli_fasta)
    for cdir in DEFAULT_INPUT_DIRS:
        if os.path.exists(cdir):
            files = [f for f in os.listdir(cdir) if f.endswith(('.fa', '.fasta'))]
            if files:
                return os.path.join(cdir, files[0])
    print("Error: No .fa/.fasta file found in Inputs or Input directories.")
    sys.exit(1)


def load_bed_intervals(bed_path, target_chrom=None, pad_bp=0):
    intervals = []
    if not bed_path or not os.path.exists(bed_path):
        return intervals

    open_fn = gzip.open if bed_path.endswith('.gz') else open
    norm_target = target_chrom if target_chrom and target_chrom.startswith('chr') else f"chr{target_chrom}" if target_chrom else None

    with open_fn(bed_path, 'rt') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith(('#', 'track', 'browser')):
                continue
            parts = line.split()
            if len(parts) >= 3:
                chrom = parts[0]
                norm_chrom = chrom if chrom.startswith('chr') else f"chr{chrom}"
                if norm_target and norm_chrom.lower() != norm_target.lower():
                    continue
                try:
                    start = max(0, int(parts[1]) - pad_bp)
                    end = int(parts[2]) + pad_bp
                    if start < end:
                        intervals.append((start, end))
                except ValueError:
                    continue
    return intervals


def merge_intervals(intervals):
    if not intervals:
        return np.empty((0, 2), dtype=np.int64)

    sorted_intervals = sorted(intervals, key=lambda x: x[0])
    merged = []
    curr_start, curr_end = sorted_intervals[0]

    for s, e in sorted_intervals[1:]:
        if s <= curr_end:
            curr_end = max(curr_end, e)
        else:
            merged.append((curr_start, curr_end))
            curr_start, curr_end = s, e
    merged.append((curr_start, curr_end))

    return np.array(merged, dtype=np.int64)


def mask_positions(positions, merged_intervals):
    if len(positions) == 0 or len(merged_intervals) == 0:
        return positions, np.zeros(len(positions), dtype=bool)

    starts = merged_intervals[:, 0]
    ends = merged_intervals[:, 1]

    idx = np.searchsorted(starts, positions, side='right') - 1
    is_masked = (idx >= 0) & (positions < ends[idx])

    return positions[~is_masked]


def extract_cpg_positions(fasta_path, mask_softmasked=True):
    print(f"Reading FASTA file: {fasta_path}")
    chrom_name = "chr1"
    sequence_chunks = []

    with open(fasta_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith('>'):
                chrom_name = line[1:].split()[0]
            else:
                sequence_chunks.append(line)

    full_seq_raw = "".join(sequence_chunks)
    print(f"  - Loaded sequence for '{chrom_name}' ({len(full_seq_raw):,} bp)")

    if mask_softmasked:
        print("  - Using soft-masked FASTA (uppercase CGs only)...")
        cpg_pos = np.array([m.start() for m in re.finditer(r'CG', full_seq_raw)], dtype=np.int64)
    else:
        print("  - Using unmasked FASTA (all CGs)...")
        cpg_pos = np.array([m.start() for m in re.finditer(r'CG', full_seq_raw.upper())], dtype=np.int64)

    return chrom_name, cpg_pos


def compute_sweep(pos, eps_range):
    pos = np.sort(pos)
    n_sites = len(pos)
    if n_sites <= 1:
        return np.zeros(len(eps_range)), np.zeros(len(eps_range))

    gaps = np.diff(pos)
    sorted_gaps = np.sort(gaps)
    n_bridged = np.searchsorted(sorted_gaps, eps_range, side='right')
    counts = n_sites - n_bridged

    decay_rate = -np.gradient(counts, eps_range)
    decay_rate = np.clip(decay_rate, a_min=0, a_max=None)
    return counts, decay_rate


def run_mc_simulations(base_pos, dropout_rates, n_trials, eps_range):
    n_base = len(base_pos)
    results_by_rate = []

    print(f"\nRunning Monte Carlo Demethylation Simulation ({n_trials} trials per dropout rate)...")
    for rate in dropout_rates:
        keep_fraction = 1.0 - rate
        k_sites = int(round(n_base * keep_fraction))

        print(f"  - Dropout {rate*100:2.0f}% -> Keeping {k_sites:,} / {n_base:,} CpGs")

        counts_trials = np.zeros((n_trials, len(eps_range)))
        decay_trials = np.zeros((n_trials, len(eps_range)))

        for trial in range(n_trials):
            if rate == 0.0:
                sampled_pos = base_pos
            else:
                sampled_pos = np.random.choice(base_pos, size=k_sites, replace=False)

            counts, decay = compute_sweep(sampled_pos, eps_range)
            counts_trials[trial, :] = counts
            decay_trials[trial, :] = decay

        mean_counts = np.mean(counts_trials, axis=0)
        mean_decay = np.mean(decay_trials, axis=0)
        std_decay = np.std(decay_trials, axis=0)

        results_by_rate.append({
            "rate_pct": int(round(rate * 100)),
            "keep_pct": int(round(keep_fraction * 100)),
            "n_sites": k_sites,
            "mean_counts": mean_counts,
            "mean_decay": mean_decay,
            "std_decay": std_decay
        })

    return results_by_rate


def build_mc_html_dashboard(mc_results, eps_range, chrom_name, args, out_path):
    eps_list = eps_range.tolist()
    palette = ["#1e293b", "#2563eb", "#0284c7", "#0d9488", "#16a34a", "#ca8a04", "#ea580c", "#dc2626"]

    json_payload = {
        "chrom": chrom_name,
        "max_eps": args.max_eps,
        "n_trials": args.n_trials,
        "eps_range": eps_list,
        "series": []
    }

    for i, res in enumerate(mc_results):
        color = palette[i % len(palette)]
        json_payload["series"].append({
            "rate_pct": res["rate_pct"],
            "label": f"{res['rate_pct']}% Loss ({res['n_sites']:,} CpGs)",
            "n_sites": res["n_sites"],
            "color": color,
            "mean_counts": res["mean_counts"].tolist(),
            "mean_decay": res["mean_decay"].tolist(),
            "std_decay": res["std_decay"].tolist(),
            "norm_decay_remaining": (res["mean_decay"] / max(res["n_sites"], 1)).tolist(),
            "norm_decay_baseline": (res["mean_decay"] / max(mc_results[0]["n_sites"], 1)).tolist()
        })

    json_str = json.dumps(json_payload)

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Monte Carlo CpG Demethylation Simulation — {chrom_name}</title>
    <script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
    <style>
        :root {{
            --bg-color: #f8fafc;
            --card-bg: #ffffff;
            --border-color: #e2e8f0;
            --text-primary: #0f172a;
            --text-secondary: #475569;
        }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
            background-color: var(--bg-color);
            color: var(--text-primary);
            margin: 0;
            padding: 24px;
        }}
        .header-card {{
            background: var(--card-bg);
            border: 1px solid var(--border-color);
            border-radius: 12px;
            padding: 24px;
            margin-bottom: 24px;
            box-shadow: 0 1px 3px rgba(0,0,0,0.05);
        }}
        .header-title {{
            font-size: 22px;
            font-weight: 700;
            margin: 0 0 8px 0;
        }}
        .header-subtitle {{
            font-size: 14px;
            color: var(--text-secondary);
            margin: 0 0 16px 0;
        }}
        .grid-layout {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 20px;
            margin-bottom: 20px;
        }}
        .card {{
            background: var(--card-bg);
            border: 1px solid var(--border-color);
            border-radius: 12px;
            padding: 20px;
            box-shadow: 0 1px 3px rgba(0,0,0,0.03);
        }}
        .full-width {{
            grid-column: span 2;
        }}
        .plot-box {{
            width: 100%;
            height: 420px;
        }}
        .plot-box-sm {{
            width: 100%;
            height: 380px;
        }}
    </style>
</head>
<body>

    <div class="header-card">
        <h1 class="header-title">Monte Carlo CpG Demethylation & Spatial Decay Model</h1>
        <div class="header-subtitle">
            Region: <strong>Cores + Repeats Masked (Open Sea)</strong> | Chromosome: <strong>{chrom_name}</strong> | Iterations/State: <strong>{args.n_trials}</strong>
        </div>
        <p style="font-size: 13px; color: #64748b; margin: 0;">
            Simulating random, uniform CpG loss (epigenetic drift) across 0% to 70% dropout rates. Tracking the collapse of 4 bp, 6 bp, and 9–10 bp micro-peaks.
        </p>
    </div>

    <div class="grid-layout">
        <div class="card full-width">
            <div id="plot-velocity-full" class="plot-box"></div>
        </div>
        <div class="card">
            <div id="plot-velocity-zoom" class="plot-box-sm"></div>
        </div>
        <div class="card">
            <div id="plot-velocity-norm" class="plot-box-sm"></div>
        </div>
        <div class="card full-width">
            <div id="plot-counts-decay" class="plot-box"></div>
        </div>
    </div>

    <script>
        const payload = {json_str};

        const tracesFull = payload.series.map(s => ({{
            x: payload.eps_range,
            y: s.mean_decay,
            type: 'scatter',
            mode: 'lines',
            name: s.label,
            line: {{ color: s.color, width: 2 }},
            hovertemplate: 'Epsilon: %{{x}} bp<br>Velocity: %{{y:,.1f}}<extra></extra>'
        }}));

        Plotly.newPlot('plot-velocity-full', tracesFull, {{
            title: {{ text: '<b>A. Merging Velocity Profile Across Demethylation States (-dN/dE)</b>', font: {{ size: 14 }} }},
            xaxis: {{ title: 'Epsilon (bp)', gridcolor: '#f1f5f9' }},
            yaxis: {{ title: 'Merged Clusters / 1 bp ΔE', gridcolor: '#f1f5f9' }},
            hovermode: 'x unified',
            legend: {{ orientation: 'h', y: -0.18 }},
            margin: {{ l: 60, r: 20, t: 40, b: 60 }}
        }}, {{ responsive: true }});

        const tracesZoom = payload.series.map(s => ({{
            x: payload.eps_range.slice(0, 25),
            y: s.mean_decay.slice(0, 25),
            type: 'scatter',
            mode: 'lines+markers',
            marker: {{ size: 4 }},
            name: s.label,
            line: {{ color: s.color, width: 2 }},
            showlegend: false,
            hovertemplate: 'Eps: %{{x}} bp<br>Vel: %{{y:,.1f}}<extra></extra>'
        }}));

        Plotly.newPlot('plot-velocity-zoom', tracesZoom, {{
            title: {{ text: '<b>B. Micro-Peak Collapse Zoom (1–25 bp)</b>', font: {{ size: 13 }} }},
            xaxis: {{ title: 'Epsilon (bp)', dtick: 2, gridcolor: '#f1f5f9' }},
            yaxis: {{ title: 'Merged Clusters / bp', gridcolor: '#f1f5f9' }},
            hovermode: 'x unified',
            margin: {{ l: 60, r: 20, t: 40, b: 50 }}
        }}, {{ responsive: true }});

        const tracesNorm = payload.series.map(s => ({{
            x: payload.eps_range.slice(0, 30),
            y: s.norm_decay_remaining.slice(0, 30),
            type: 'scatter',
            mode: 'lines',
            name: s.label,
            line: {{ color: s.color, width: 2 }},
            showlegend: false,
            hovertemplate: 'Eps: %{{x}} bp<br>Rel Vel: %{{y:.4f}}<extra></extra>'
        }}));

        Plotly.newPlot('plot-velocity-norm', tracesNorm, {{
            title: {{ text: '<b>C. Relative Density Distortion (Velocity / Surviving CpGs)</b>', font: {{ size: 13 }} }},
            xaxis: {{ title: 'Epsilon (bp)', gridcolor: '#f1f5f9' }},
            yaxis: {{ title: 'Merged / Surviving CpG', gridcolor: '#f1f5f9' }},
            hovermode: 'x unified',
            margin: {{ l: 60, r: 20, t: 40, b: 50 }}
        }}, {{ responsive: true }});

        const tracesCounts = payload.series.map(s => ({{
            x: payload.eps_range,
            y: s.mean_counts,
            type: 'scatter',
            mode: 'lines',
            name: s.label,
            line: {{ color: s.color, width: 2 }},
            showlegend: false,
            hovertemplate: 'Eps: %{{x}} bp<br>Clusters: %{{y:,.0f}}<extra></extra>'
        }}));

        Plotly.newPlot('plot-counts-decay', tracesCounts, {{
            title: {{ text: '<b>D. Absolute Cluster Count Decay N(E)</b>', font: {{ size: 14 }} }},
            xaxis: {{ title: 'Epsilon (bp)', gridcolor: '#f1f5f9' }},
            yaxis: {{ title: 'Total Clusters (N)', gridcolor: '#f1f5f9' }},
            hovermode: 'x unified',
            margin: {{ l: 60, r: 20, t: 40, b: 50 }}
        }}, {{ responsive: true }});
    </script>
</body>
</html>
"""

    with open(out_path, "w") as f:
        f.write(html_content)

    print(f"\nMonte Carlo Dashboard successfully generated at:\n  -> {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Monte Carlo CpG Demethylation Simulation Dashboard")
    parser.add_argument("-i", "--fasta", help="Input FASTA path")
    parser.add_argument("--cpgi", default=os.path.join(DEFAULT_ANNOT_DIR, "cpgIslands_chr1_hg38.bed"), help="CpG Islands BED")
    parser.add_argument("--repeats", default=os.path.join(DEFAULT_ANNOT_DIR, "repeats_chr1_hg38.bed"), help="Repeats BED")
    parser.add_argument("-o", "--output_dir", default=DEFAULT_OUTPUT_DIR, help="Output directory")
    parser.add_argument("--max_eps", type=int, default=200, help="Max epsilon in bp")
    parser.add_argument("--step_eps", type=int, default=1, help="Epsilon step size in bp")
    parser.add_argument("--n_trials", type=int, default=50, help="Number of Monte Carlo trials per dropout rate")

    args = parser.parse_args()

    fasta_path = resolve_fasta(args.fasta)

    chrom_name, cpg_upper = extract_cpg_positions(fasta_path, mask_softmasked=True)

    intervals = []
    if args.cpgi:
        intervals.extend(load_bed_intervals(args.cpgi, target_chrom=chrom_name, pad_bp=0))
    if args.repeats:
        intervals.extend(load_bed_intervals(args.repeats, target_chrom=chrom_name, pad_bp=0))

    if intervals:
        merged = merge_intervals(intervals)
        base_positions = mask_positions(cpg_upper, merged)
    else:
        base_positions = cpg_upper

    print(f"  - Baseline (0% Dropout) Open Sea CpGs: {len(base_positions):,}")

    eps_range = np.arange(args.step_eps, args.max_eps + args.step_eps, args.step_eps)
    dropout_rates = [0.0, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70]

    mc_results = run_mc_simulations(base_positions, dropout_rates, args.n_trials, eps_range)

    os.makedirs(args.output_dir, exist_ok=True)
    out_html = os.path.join(args.output_dir, "chr1_cpg_demethylation_mc_dashboard.html")
    build_mc_html_dashboard(mc_results, eps_range, chrom_name, args, out_html)


if __name__ == "__main__":
    main()
