import os
import sys
import re
import gzip
import json
import argparse
import numpy as np
 
# Directory resolution
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DBSCAN_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
INPUTS_DIR = os.path.join(DBSCAN_DIR, "Inputs")
OUTPUT_DIR = os.path.join(DBSCAN_DIR, "multi_species_local")
 
SPECIES_DEFS = {
    "human": {
        "name": "Human (GRCh38)",
        "fasta_candidates": [
            os.path.join(INPUTS_DIR, "chr1.fa"),
            os.path.join(INPUTS_DIR, "chr1_human.fa"),
        ],
        "cpgi": os.path.join(DBSCAN_DIR, "Human_annotations", "cpgIslands_chr1_hg38.bed"),
        "repeats": os.path.join(DBSCAN_DIR, "Human_annotations", "repeats_chr1_hg38.bed"),
    },
    "mouse": {
        "name": "Mouse (mm39)",
        "fasta_candidates": [
            os.path.join(INPUTS_DIR, "chr1_mouse.fa"),
        ],
        "cpgi": os.path.join(DBSCAN_DIR, "Mouse_annotations", "cpgIslands_chr1_mm39.bed"),
        "repeats": os.path.join(DBSCAN_DIR, "Mouse_annotations", "repeats_chr1_mm39.bed"),
    },
    "macaque": {
        "name": "Macaque (rheMac10)",
        "fasta_candidates": [
            os.path.join(INPUTS_DIR, "chr1_macaque.fa"),
        ],
        "cpgi": os.path.join(DBSCAN_DIR, "Macaque_annotations", "cpgIslands_chr1_rheMac10.bed"),
        "repeats": os.path.join(DBSCAN_DIR, "Macaque_annotations", "repeats_chr1_rheMac10.bed"),
    }
}
 
 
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
        return positions
 
    starts = merged_intervals[:, 0]
    ends = merged_intervals[:, 1]
 
    idx = np.searchsorted(starts, positions, side='right') - 1
    is_masked = (idx >= 0) & (positions < ends[idx])
 
    return positions[~is_masked]
 
 
def extract_cpg_positions(fasta_path, mask_softmasked=True):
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
 
    if mask_softmasked:
        cpg_pos = np.array([m.start() for m in re.finditer(r'CG', full_seq_raw)], dtype=np.int64)
    else:
        cpg_pos = np.array([m.start() for m in re.finditer(r'CG', full_seq_raw.upper())], dtype=np.int64)
 
    return chrom_name, len(full_seq_raw), cpg_pos
 
 
def compute_sweep(pos, eps_range):
    pos = np.sort(pos)
    n_sites = len(pos)
    step = eps_range[1] - eps_range[0] if len(eps_range) > 1 else 1
    if n_sites <= 1:
        return np.full(len(eps_range), n_sites), np.zeros(len(eps_range))
 
    sorted_gaps = np.sort(np.diff(pos))
    bridged      = np.searchsorted(sorted_gaps, eps_range,        side='right')
    bridged_prev = np.searchsorted(sorted_gaps, eps_range - step, side='right')
    counts = n_sites - bridged
    decay_rate = (bridged - bridged_prev) / step   # merges per bp, exact
    return counts, decay_rate
 
 
def run_mc_simulations(base_pos, dropout_rates, n_trials, eps_range, species_name):
    n_base = len(base_pos)
    results_by_rate = []
 
    print(f"Running Monte Carlo Simulation for {species_name} ({n_trials} trials/dropout rate)...")
    for rate in dropout_rates:
        keep_fraction = 1.0 - rate
        k_sites = int(round(n_base * keep_fraction))
 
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
        print(f"  - Dropout {rate*100:2.0f}% -> {k_sites:,} CpGs processed")
 
    return results_by_rate
 
 
def build_html_dashboard(species_payload, eps_range, args, out_html_path):
    eps_list = eps_range.tolist()
    palette = ["#1e293b", "#2563eb", "#0284c7", "#0d9488", "#16a34a", "#ca8a04", "#ea580c", "#dc2626"]
 
    json_data = {
        "max_eps": args.max_eps,
        "n_trials": args.n_trials,
        "eps_range": eps_list,
        "species_data": {}
    }
 
    for sp_key, sp_val in species_payload.items():
        sp_series = []
        for i, res in enumerate(sp_val["mc_results"]):
            color = palette[i % len(palette)]
            sp_series.append({
                "rate_pct": res["rate_pct"],
                "label": f"{res['rate_pct']}% Loss ({res['n_sites']:,} CpGs)",
                "n_sites": res["n_sites"],
                "color": color,
                "mean_counts": res["mean_counts"].tolist(),
                "mean_decay": res["mean_decay"].tolist(),
                "std_decay": res["std_decay"].tolist(),
                "norm_decay_remaining": (res["mean_decay"] / max(res["n_sites"], 1)).tolist(),
            })
 
        json_data["species_data"][sp_key] = {
            "name": sp_val["name"],
            "chrom": sp_val["chrom"],
            "base_cpgs": sp_val["base_cpgs"],
            "series": sp_series
        }
 
    json_str = json.dumps(json_data)
 
    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>3-Species Monte Carlo Epigenetic Drift Dashboard</title>
    <script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
    <style>
        :root {{
            --bg-color: #f8fafc;
            --card-bg: #ffffff;
            --border-color: #e2e8f0;
            --text-primary: #0f172a;
            --text-secondary: #475569;
            --blue-soft: #2563eb;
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
            margin-bottom: 20px;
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
            margin: 0;
        }}
        .tab-bar {{
            display: flex;
            gap: 8px;
            border-bottom: 2px solid var(--border-color);
            margin-bottom: 20px;
        }}
        .tab-btn {{
            border: none;
            background: transparent;
            padding: 10px 20px;
            font-size: 14px;
            font-weight: 600;
            color: var(--text-secondary);
            cursor: pointer;
            border-bottom: 3px solid transparent;
            transition: all 0.2s ease;
        }}
        .tab-btn.active {{
            color: var(--blue-soft);
            border-bottom-color: var(--blue-soft);
            background: #eff6ff;
            border-radius: 6px 6px 0 0;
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
        <h1 class="header-title">3-Species Monte Carlo CpG Demethylation Dashboard</h1>
        <p class="header-subtitle">
            Open Sea CpGs (Cores + Repeats Masked) | Monte Carlo Iterations: <strong>{args.n_trials}</strong> | Epsilon: <strong>1–{args.max_eps} bp</strong>
        </p>
    </div>
 
    <div class="tab-bar">
        <button class="tab-btn active" id="tab-human" onclick="setSpecies('human')">Human (GRCh38)</button>
        <button class="tab-btn" id="tab-mouse" onclick="setSpecies('mouse')">Mouse (mm39)</button>
        <button class="tab-btn" id="tab-macaque" onclick="setSpecies('macaque')">Macaque (rheMac10)</button>
        <button class="tab-btn" id="tab-compare" onclick="setSpecies('compare')">Cross-Species Overlay Comparison</button>
    </div>
 
    <div id="single-species-view">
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
    </div>
 
    <div id="comparison-view" style="display: none;">
        <div class="grid-layout">
            <div class="card full-width">
                <div id="plot-comp-baseline-zoom" class="plot-box"></div>
            </div>
            <div class="card full-width">
                <div id="plot-comp-norm-zoom" class="plot-box"></div>
            </div>
        </div>
    </div>
 
    <script>
        const payload = {json_str};
        let currentSpecies = 'human';
 
        function setSpecies(sp) {{
            currentSpecies = sp;
            document.querySelectorAll('.tab-btn').forEach(btn => btn.classList.remove('active'));
            document.getElementById(`tab-${{sp}}`).classList.add('active');
 
            if (sp === 'compare') {{
                document.getElementById('single-species-view').style.display = 'none';
                document.getElementById('comparison-view').style.display = 'block';
                renderComparisonPlots();
            }} else {{
                document.getElementById('single-species-view').style.display = 'block';
                document.getElementById('comparison-view').style.display = 'none';
                renderSingleSpeciesPlots();
            }}
        }}
 
        function renderSingleSpeciesPlots() {{
            const spData = payload.species_data[currentSpecies];
 
            const tracesFull = spData.series.map(s => ({{
                x: payload.eps_range,
                y: s.mean_decay,
                type: 'scatter',
                mode: 'lines',
                name: s.label,
                line: {{ color: s.color, width: 2 }},
                hovertemplate: 'Epsilon: %{{x}} bp<br>Velocity: %{{y:,.1f}}<extra></extra>'
            }}));
 
            Plotly.newPlot('plot-velocity-full', tracesFull, {{
                title: {{ text: `<b>A. ${{spData.name}} — Merging Velocity Profile Across Demethylation States (-dN/dE)</b>`, font: {{ size: 14 }} }},
                xaxis: {{ title: 'Epsilon (bp)', gridcolor: '#f1f5f9' }},
                yaxis: {{ title: 'Merged Clusters / 1 bp ΔE', gridcolor: '#f1f5f9' }},
                hovermode: 'x unified',
                legend: {{ orientation: 'h', y: -0.18 }},
                margin: {{ l: 60, r: 20, t: 40, b: 60 }}
            }}, {{ responsive: true }});
 
            const tracesZoom = spData.series.map(s => ({{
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
                title: {{ text: `<b>B. ${{spData.name}} — Micro-Peak Collapse Zoom (1–25 bp)</b>`, font: {{ size: 13 }} }},
                xaxis: {{ title: 'Epsilon (bp)', dtick: 2, gridcolor: '#f1f5f9' }},
                yaxis: {{ title: 'Merged Clusters / bp', gridcolor: '#f1f5f9' }},
                hovermode: 'x unified',
                margin: {{ l: 60, r: 20, t: 40, b: 50 }}
            }}, {{ responsive: true }});
 
            const tracesNorm = spData.series.map(s => ({{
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
                title: {{ text: `<b>C. ${{spData.name}} — Relative Density Distortion (Velocity / Surviving CpGs)</b>`, font: {{ size: 13 }} }},
                xaxis: {{ title: 'Epsilon (bp)', gridcolor: '#f1f5f9' }},
                yaxis: {{ title: 'Merged / Surviving CpG', gridcolor: '#f1f5f9' }},
                hovermode: 'x unified',
                margin: {{ l: 60, r: 20, t: 40, b: 50 }}
            }}, {{ responsive: true }});
 
            const tracesCounts = spData.series.map(s => ({{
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
                title: {{ text: `<b>D. ${{spData.name}} — Absolute Cluster Count Decay N(E)</b>`, font: {{ size: 14 }} }},
                xaxis: {{ title: 'Epsilon (bp)', gridcolor: '#f1f5f9' }},
                yaxis: {{ title: 'Total Clusters (N)', gridcolor: '#f1f5f9' }},
                hovermode: 'x unified',
                margin: {{ l: 60, r: 20, t: 40, b: 50 }}
            }}, {{ responsive: true }});
        }}
 
        function renderComparisonPlots() {{
            const spColors = {{ human: '#2563eb', macaque: '#0d9488', mouse: '#dc2626' }};
 
            const tracesBase = Object.keys(payload.species_data).map(sp => {{
                const spD = payload.species_data[sp];
                const s0 = spD.series[0];
                return {{
                    x: payload.eps_range.slice(0, 30),
                    y: s0.mean_decay.slice(0, 30),
                    type: 'scatter',
                    mode: 'lines+markers',
                    marker: {{ size: 5 }},
                    name: `${{spD.name}} (${{s0.n_sites.toLocaleString()}} CpGs)`,
                    line: {{ color: spColors[sp], width: 2.5 }},
                    hovertemplate: 'Eps: %{{x}} bp<br>Vel: %{{y:,.1f}}<extra></extra>'
                }};
            }});
 
            Plotly.newPlot('plot-comp-baseline-zoom', tracesBase, {{
                title: {{ text: '<b>Cross-Species Baseline Micro-Peak Geometry (0% Demethylation, 1–30 bp)</b>', font: {{ size: 14 }} }},
                xaxis: {{ title: 'Epsilon (bp)', dtick: 2, gridcolor: '#f1f5f9' }},
                yaxis: {{ title: 'Merged Clusters / bp', gridcolor: '#f1f5f9' }},
                hovermode: 'x unified',
                legend: {{ orientation: 'h', y: -0.18 }},
                margin: {{ l: 60, r: 20, t: 40, b: 60 }}
            }}, {{ responsive: true }});
 
            const tracesNormBase = Object.keys(payload.species_data).map(sp => {{
                const spD = payload.species_data[sp];
                const s0 = spD.series[0];
                return {{
                    x: payload.eps_range.slice(0, 30),
                    y: s0.norm_decay_remaining.slice(0, 30),
                    type: 'scatter',
                    mode: 'lines+markers',
                    marker: {{ size: 5 }},
                    name: `${{spD.name}} (Normalized)`,
                    line: {{ color: spColors[sp], width: 2.5 }},
                    hovertemplate: 'Eps: %{{x}} bp<br>Rel Vel: %{{y:.4f}}<extra></extra>'
                }};
            }});
 
            Plotly.newPlot('plot-comp-norm-zoom', tracesNormBase, {{
                title: {{ text: '<b>Cross-Species Relative Density Micro-Peaks (Velocity / Baseline CpGs)</b>', font: {{ size: 14 }} }},
                xaxis: {{ title: 'Epsilon (bp)', dtick: 2, gridcolor: '#f1f5f9' }},
                yaxis: {{ title: 'Merged / Baseline CpG', gridcolor: '#f1f5f9' }},
                hovermode: 'x unified',
                legend: {{ orientation: 'h', y: -0.18 }},
                margin: {{ l: 60, r: 20, t: 40, b: 60 }}
            }}, {{ responsive: true }});
        }}
 
        renderSingleSpeciesPlots();
    </script>
</body>
</html>
"""
 
    with open(out_html_path, "w") as f:
        f.write(html_content)
 
    print(f"\n3-Species Monte Carlo Drift Dashboard generated at:\n  -> {out_html_path}")
 
 
def main():
    parser = argparse.ArgumentParser(description="Multi-Species Monte Carlo CpG Drift Dashboard")
    parser.add_argument("-o", "--output_dir", default=OUTPUT_DIR, help="Output directory")
    parser.add_argument("--max_eps", type=int, default=200, help="Max epsilon in bp")
    parser.add_argument("--step_eps", type=int, default=1, help="Epsilon step size in bp")
    parser.add_argument("--n_trials", type=int, default=100, help="Number of Monte Carlo trials per dropout rate")
 
    args = parser.parse_args()
 
    eps_range = np.arange(args.step_eps, args.max_eps + args.step_eps, args.step_eps)
    dropout_rates = [0.0, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70]
 
    species_payload = {}
 
    for sp_key, sp_cfg in SPECIES_DEFS.items():
        print(f"\n==========================================")
        print(f" Monte Carlo Drift Simulation: {sp_cfg['name']}")
        print(f"==========================================")
 
        fasta_path = None
        for cand in sp_cfg["fasta_candidates"]:
            if os.path.exists(cand):
                fasta_path = cand
                break
 
        if not fasta_path:
            print(f"Warning: Missing FASTA for {sp_key} in {INPUTS_DIR}. Skipping...")
            continue
 
        chrom_name, seq_len, cpg_upper = extract_cpg_positions(fasta_path, mask_softmasked=True)
 
        intervals = []
        if sp_cfg["cpgi"]:
            intervals.extend(load_bed_intervals(sp_cfg["cpgi"], target_chrom=chrom_name, pad_bp=0))
        if sp_cfg["repeats"]:
            intervals.extend(load_bed_intervals(sp_cfg["repeats"], target_chrom=chrom_name, pad_bp=0))
 
        if intervals:
            merged = merge_intervals(intervals)
            base_positions = mask_positions(cpg_upper, merged)
        else:
            base_positions = cpg_upper
 
        print(f"  - Baseline (0% Loss) Open Sea CpGs: {len(base_positions):,}")
 
        mc_results = run_mc_simulations(base_positions, dropout_rates, args.n_trials, eps_range, sp_cfg["name"])
 
        species_payload[sp_key] = {
            "name": sp_cfg["name"],
            "chrom": chrom_name,
            "base_cpgs": len(base_positions),
            "mc_results": mc_results
        }
 
    os.makedirs(args.output_dir, exist_ok=True)
    out_html_path = os.path.join(args.output_dir, "three_species_drift_dashboard.html")
 
    print("\nRendering Multi-Species Interactive Drift Dashboard...")
    build_html_dashboard(species_payload, eps_range, args, out_html_path)
 
 
if __name__ == "__main__":
    main()