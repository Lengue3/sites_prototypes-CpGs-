#!/usr/bin/env python3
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
            os.path.join(INPUTS_DIR, "human_autosomes.fa.gz"),
        ],
        "cpgi": os.path.join(DBSCAN_DIR, "Human_annotations", "cpgIslands_hg38.bed.gz"),
        "repeats": os.path.join(DBSCAN_DIR, "Human_annotations", "repeats_hg38.bed.gz"),
    },
    "mouse": {
        "name": "Mouse (mm39)",
        "fasta_candidates": [
            os.path.join(INPUTS_DIR, "mouse_autosomes.fa.gz"),
        ],
        "cpgi": os.path.join(DBSCAN_DIR, "Mouse_annotations", "cpgIslands_mm39.bed.gz"),
        "repeats": os.path.join(DBSCAN_DIR, "Mouse_annotations", "repeats_mm39.bed.gz"),
    },
    "macaque": {
        "name": "Macaque (rheMac10)",
        "fasta_candidates": [
            os.path.join(INPUTS_DIR, "macaque_autosomes.fa.gz"),
        ],
        "cpgi": os.path.join(DBSCAN_DIR, "Macaque_annotations", "cpgIslands_rheMac10.bed.gz"),
        "repeats": os.path.join(DBSCAN_DIR, "Macaque_annotations", "repeats_rheMac10.bed.gz"),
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


def extract_cpg_positions(fasta_path, target_chrom="chr1"):
    chrom_name = target_chrom
    sequence_chunks = []
    in_target = False

    open_fn = gzip.open if fasta_path.endswith('.gz') else open
    with open_fn(fasta_path, 'rt') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith('>'):
                if in_target:
                    break  # finished chr1 record, stop reading the rest of the file
                raw_chrom = line[1:].split()[0]
                norm_chrom = raw_chrom if raw_chrom.startswith('chr') else f"chr{raw_chrom}"
                in_target = (norm_chrom == target_chrom)
            elif in_target:
                sequence_chunks.append(line)

    if not sequence_chunks:
        raise ValueError(f"{target_chrom} not found in {fasta_path}")

    full_seq_raw = "".join(sequence_chunks)

    cpg_upper = np.array([m.start() for m in re.finditer(r'CG', full_seq_raw)], dtype=np.int64)
    cpg_all = np.array([m.start() for m in re.finditer(r'CG', full_seq_raw.upper())], dtype=np.int64)

    return chrom_name, len(full_seq_raw), cpg_all, cpg_upper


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


def build_html_dashboard(species_payload, eps_range, args, out_html_path):
    eps_list = eps_range.tolist()
    
    json_data = {
        "max_eps": args.max_eps,
        "eps_range": eps_list,
        "species_data": species_payload
    }

    json_str = json.dumps(json_data)

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>3-Species CpG 1D DBSCAN 12-Way Dashboard</title>
    <script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
    <style>
        :root {{
            --bg-color: #f8fafc;
            --card-bg: #ffffff;
            --border-color: #e2e8f0;
            --text-primary: #0f172a;
            --text-secondary: #475569;
            --blue-soft: #2563eb;
            --red-unm: #dc2626;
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
            margin: 0 0 16px 0;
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
        .controls-row {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 16px;
            margin-top: 12px;
        }}
        .mode-toggle {{
            display: inline-flex;
            background: #f1f5f9;
            padding: 4px;
            border-radius: 8px;
            border: 1px solid var(--border-color);
        }}
        .mode-btn {{
            border: none;
            background: transparent;
            padding: 8px 16px;
            font-size: 13px;
            font-weight: 600;
            color: var(--text-secondary);
            border-radius: 6px;
            cursor: pointer;
        }}
        .mode-btn.active {{
            background: var(--card-bg);
            color: var(--text-primary);
            box-shadow: 0 1px 2px rgba(0,0,0,0.1);
        }}
        .legend-pills {{
            display: flex;
            gap: 16px;
            font-size: 13px;
            font-weight: 500;
        }}
        .pill {{
            display: flex;
            align-items: center;
            gap: 6px;
        }}
        .pill-line {{
            width: 20px;
            height: 3px;
            border-radius: 2px;
        }}
        .grid-container {{
            display: flex;
            flex-direction: column;
            gap: 20px;
        }}
        .row-card {{
            background: var(--card-bg);
            border: 1px solid var(--border-color);
            border-radius: 12px;
            padding: 16px 20px 8px 20px;
            box-shadow: 0 1px 3px rgba(0,0,0,0.03);
        }}
        .row-header {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 8px;
            padding-bottom: 8px;
            border-bottom: 1px solid #f1f5f9;
        }}
        .row-title {{
            font-size: 15px;
            font-weight: 700;
        }}
        .row-badge {{
            font-size: 12px;
            background: #f1f5f9;
            color: var(--text-secondary);
            padding: 4px 10px;
            border-radius: 6px;
            border: 1px solid var(--border-color);
        }}
        .plots-wrapper {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 16px;
        }}
        .plot-box {{
            width: 100%;
            height: 280px;
        }}
    </style>
</head>
<body>

    <div class="header-card">
        <h1 class="header-title">Comparative Mammalian 12-Way CpG DBSCAN Dashboard</h1>
        <div class="header-subtitle">
            Evaluating 1D clustering dynamics across <strong>Human (GRCh38)</strong>, <strong>Mouse (mm39)</strong>, and <strong>Macaque (rheMac10)</strong> chromosome 1 (1–{args.max_eps} bp).
        </div>

        <div class="controls-row">
            <div class="mode-toggle">
                <button class="mode-btn active" id="btn-abs" onclick="setMode('absolute')">Absolute Counts N(E)</button>
                <button class="mode-btn" id="btn-norm" onclick="setMode('normalized')">Normalized Relative (N / N₀)</button>
            </div>
            <div class="legend-pills">
                <div class="pill">
                    <div class="pill-line" style="background: var(--blue-soft);"></div>
                    <span>Soft-masked FASTA (Uppercase CGs)</span>
                </div>
                <div class="pill">
                    <div class="pill-line" style="background: var(--red-unm); border-top: 2px dashed var(--red-unm);"></div>
                    <span>Unmasked FASTA (All CGs)</span>
                </div>
            </div>
        </div>
    </div>

    <div class="tab-bar">
        <button class="tab-btn active" id="tab-human" onclick="setSpecies('human')">Human (GRCh38)</button>
        <button class="tab-btn" id="tab-mouse" onclick="setSpecies('mouse')">Mouse (mm39)</button>
        <button class="tab-btn" id="tab-macaque" onclick="setSpecies('macaque')">Macaque (rheMac10)</button>
    </div>

    <div class="grid-container" id="dashboard-grid"></div>

    <script>
        const payload = {json_str};
        let currentSpecies = 'human';
        let currentMode = 'absolute';

        function setSpecies(sp) {{
            currentSpecies = sp;
            document.querySelectorAll('.tab-btn').forEach(btn => btn.classList.remove('active'));
            document.getElementById(`tab-${{sp}}`).classList.add('active');
            renderGrid();
        }}

        function setMode(mode) {{
            currentMode = mode;
            document.getElementById('btn-abs').classList.toggle('active', mode === 'absolute');
            document.getElementById('btn-norm').classList.toggle('active', mode === 'normalized');
            renderGrid();
        }}

        function formatNumber(num) {{
            return num.toLocaleString();
        }}

        function renderGrid() {{
            const container = document.getElementById('dashboard-grid');
            container.innerHTML = '';

            const isNorm = currentMode === 'normalized';
            const spData = payload.species_data[currentSpecies];

            spData.groups.forEach((grp, idx) => {{
                const rowCard = document.createElement('div');
                rowCard.className = 'row-card';

                const rowHeader = document.createElement('div');
                rowHeader.className = 'row-header';
                rowHeader.innerHTML = `
                    <div class="row-title">${{grp.title}}</div>
                    <div class="row-badge">Soft: <strong>${{formatNumber(grp.soft.count)}}</strong> | Unmasked: <strong>${{formatNumber(grp.unmasked.count)}}</strong> CpGs</div>
                `;

                const plotsWrapper = document.createElement('div');
                plotsWrapper.className = 'plots-wrapper';

                const divLeft = document.createElement('div');
                divLeft.id = `plot-left-${{idx}}`;
                divLeft.className = 'plot-box';

                const divRight = document.createElement('div');
                divRight.id = `plot-right-${{idx}}`;
                divRight.className = 'plot-box';

                plotsWrapper.appendChild(divLeft);
                plotsWrapper.appendChild(divRight);

                rowCard.appendChild(rowHeader);
                rowCard.appendChild(plotsWrapper);
                container.appendChild(rowCard);

                const ySoftL = isNorm ? grp.soft.norm_counts : grp.soft.counts;
                const yUnmL = isNorm ? grp.unmasked.norm_counts : grp.unmasked.counts;
                const ySoftR = isNorm ? grp.soft.norm_decay : grp.soft.decay;
                const yUnmR = isNorm ? grp.unmasked.norm_decay : grp.unmasked.decay;

                const traceLeftSoft = {{
                    x: payload.eps_range,
                    y: ySoftL,
                    type: 'scatter',
                    mode: 'lines',
                    name: 'Soft-masked',
                    line: {{ color: '#2563eb', width: 2 }},
                    hovertemplate: 'Epsilon: %{{x}} bp<br>Clusters: %{{y:,.0f}}<extra></extra>'
                }};
                const traceLeftUnm = {{
                    x: payload.eps_range,
                    y: yUnmL,
                    type: 'scatter',
                    mode: 'lines',
                    name: 'Unmasked',
                    line: {{ color: '#dc2626', width: 2, dash: 'dash' }},
                    hovertemplate: 'Epsilon: %{{x}} bp<br>Clusters: %{{y:,.0f}}<extra></extra>'
                }};

                const traceRightSoft = {{
                    x: payload.eps_range,
                    y: ySoftR,
                    type: 'scatter',
                    mode: 'lines',
                    name: 'Soft-masked',
                    line: {{ color: '#2563eb', width: 2 }},
                    hovertemplate: 'Epsilon: %{{x}} bp<br>Velocity: %{{y:,.2f}}<extra></extra>'
                }};
                const traceRightUnm = {{
                    x: payload.eps_range,
                    y: yUnmR,
                    type: 'scatter',
                    mode: 'lines',
                    name: 'Unmasked',
                    line: {{ color: '#dc2626', width: 2, dash: 'dash' }},
                    hovertemplate: 'Epsilon: %{{x}} bp<br>Velocity: %{{y:,.2f}}<extra></extra>'
                }};

                const layoutBase = {{
                    margin: {{ l: 55, r: 20, t: 30, b: 40 }},
                    showlegend: false,
                    hovermode: 'x unified',
                    paper_bgcolor: 'rgba(0,0,0,0)',
                    plot_bgcolor: 'rgba(0,0,0,0)',
                    xaxis: {{ title: 'Epsilon (bp)', gridcolor: '#f1f5f9' }}
                }};

                const layoutLeft = {{
                    ...layoutBase,
                    title: {{ text: isNorm ? 'Normalized Cluster Decay (N / N₀)' : 'Cluster Count Decay N(E)', font: {{ size: 12, color: '#475569' }} }},
                    yaxis: {{ title: isNorm ? 'N / N₀' : 'Clusters (N)', gridcolor: '#f1f5f9', range: isNorm ? [0, 1.05] : undefined }}
                }};

                const layoutRight = {{
                    ...layoutBase,
                    title: {{ text: isNorm ? 'Normalized Velocity (-dN/dE / N₀)' : 'Merging Velocity (-dN/dE)', font: {{ size: 12, color: '#475569' }} }},
                    yaxis: {{ title: isNorm ? 'Merged / N₀' : 'Merged / bp', gridcolor: '#f1f5f9' }}
                }};

                Plotly.newPlot(`plot-left-${{idx}}`, [traceLeftSoft, traceLeftUnm], layoutLeft, {{ responsive: true, displayModeBar: false }});
                Plotly.newPlot(`plot-right-${{idx}}`, [traceRightSoft, traceRightUnm], layoutRight, {{ responsive: true, displayModeBar: false }});
            }});
        }}

        renderGrid();
    </script>
</body>
</html>
"""

    with open(out_html_path, "w") as f:
        f.write(html_content)

    print(f"\nMulti-Species HTML Dashboard successfully generated at:\n  -> {out_html_path}")


def main():
    parser = argparse.ArgumentParser(description="Multi-Species 12-Way CpG DBSCAN Dashboard")
    parser.add_argument("-o", "--output_dir", default=OUTPUT_DIR, help="Output directory")
    parser.add_argument("--max_eps", type=int, default=200, help="Max epsilon in bp (default: 200)")
    parser.add_argument("--step_eps", type=int, default=1, help="Epsilon step in bp (default: 1)")

    args = parser.parse_args()

    eps_range = np.arange(args.step_eps, args.max_eps + args.step_eps, args.step_eps)

    feature_groups = [
        {"title": "1. Raw / No BED Mask", "use_cpgi": False, "pad_cpgi": None, "use_repeats": False},
        {"title": "2. Cores Masked", "use_cpgi": True, "pad_cpgi": 0, "use_repeats": False},
        {"title": "3. Repeats Masked", "use_cpgi": False, "pad_cpgi": None, "use_repeats": True},
        {"title": "4. Cores + Repeats Masked", "use_cpgi": True, "pad_cpgi": 0, "use_repeats": True},
        {"title": "5. Cores + Shores (±2kb) + Repeats", "use_cpgi": True, "pad_cpgi": 2000, "use_repeats": True},
        {"title": "6. Cores + Shores + Shelves (±4kb) + Repeats", "use_cpgi": True, "pad_cpgi": 4000, "use_repeats": True},
    ]

    species_payload = {}

    for sp_key, sp_cfg in SPECIES_DEFS.items():
        print(f"\n==========================================")
        print(f" Processing Species: {sp_cfg['name']}")
        print(f"==========================================")

        fasta_path = None
        for cand in sp_cfg["fasta_candidates"]:
            if os.path.exists(cand):
                fasta_path = cand
                break

        if not fasta_path:
            print(f"Warning: Missing FASTA for {sp_key} in {INPUTS_DIR}. Skipping...")
            continue

        chrom_name, seq_len, cpg_all, cpg_upper = extract_cpg_positions(fasta_path)
        print(f"  - Loaded FASTA: {fasta_path} ({seq_len:,} bp)")

        sp_groups = []

        for grp in feature_groups:
            row_data = {"title": grp["title"]}

            for is_soft in [True, False]:
                pos = cpg_upper.copy() if is_soft else cpg_all.copy()

                intervals = []
                if grp["use_cpgi"] and sp_cfg["cpgi"]:
                    intervals.extend(load_bed_intervals(sp_cfg["cpgi"], target_chrom=chrom_name, pad_bp=grp["pad_cpgi"]))
                if grp["use_repeats"] and sp_cfg["repeats"]:
                    intervals.extend(load_bed_intervals(sp_cfg["repeats"], target_chrom=chrom_name, pad_bp=0))

                if intervals:
                    merged = merge_intervals(intervals)
                    pos = mask_positions(pos, merged)

                counts, decay_rate = compute_sweep(pos, eps_range)
                state_key = "soft" if is_soft else "unmasked"

                row_data[state_key] = {
                    "count": len(pos),
                    "counts": counts.tolist(),
                    "decay": decay_rate.tolist(),
                    "norm_counts": (counts / max(len(pos), 1)).tolist(),
                    "norm_decay": (decay_rate / max(len(pos), 1)).tolist(),
                }

            sp_groups.append(row_data)

        species_payload[sp_key] = {
            "name": sp_cfg["name"],
            "chrom": chrom_name,
            "seq_len": seq_len,
            "groups": sp_groups
        }

    os.makedirs(args.output_dir, exist_ok=True)
    out_html_path = os.path.join(args.output_dir, "three_species_12way_dashboard.html")

    print("\nBuilding Interactive Multi-Species HTML Dashboard...")
    build_html_dashboard(species_payload, eps_range, args, out_html_path)


if __name__ == "__main__":
    main()