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


def extract_cpg_positions(fasta_path):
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

    cpg_upper = np.array([m.start() for m in re.finditer(r'CG', full_seq_raw)], dtype=np.int64)
    cpg_all = np.array([m.start() for m in re.finditer(r'CG', full_seq_raw.upper())], dtype=np.int64)

    return chrom_name, cpg_all, cpg_upper


def compute_sweep(pos, eps_range, min_pts=1):
    pos = np.sort(pos)
    if len(pos) == 0:
        return np.zeros(len(eps_range)), np.zeros(len(eps_range))

    if min_pts <= 1:
        gaps = np.diff(pos)
        sorted_gaps = np.sort(gaps)
        n_bridged = np.searchsorted(sorted_gaps, eps_range, side='right')
        counts = len(pos) - n_bridged
    else:
        counts_list = []
        for eps in eps_range:
            left = np.searchsorted(pos, pos - eps, side='left')
            right = np.searchsorted(pos, pos + eps, side='right')
            is_core = (right - left) >= min_pts
            core_pos = pos[is_core]
            n_core = len(core_pos)
            if n_core == 0:
                counts_list.append(0)
            else:
                core_gaps = np.diff(core_pos)
                n_clusters = n_core - np.sum(core_gaps <= eps)
                counts_list.append(n_clusters)
        counts = np.array(counts_list, dtype=np.int64)

    decay_rate = -np.gradient(counts, eps_range)
    decay_rate = np.clip(decay_rate, a_min=0, a_max=None)
    return counts, decay_rate


def build_html_report(feature_groups, results, eps_range, args, chrom_name, out_html_path):
    eps_list = eps_range.tolist()
    
    data_payload = {
        "chrom": chrom_name,
        "max_eps": args.max_eps,
        "min_pts": args.min_pts,
        "eps_range": eps_list,
        "groups": []
    }

    for grp in feature_groups:
        row_res = [r for r in results if r["group_title"] == grp["title"]]
        soft = next(r for r in row_res if r["is_soft"])
        unm = next(r for r in row_res if not r["is_soft"])

        grp_data = {
            "title": grp["title"],
            "soft": {
                "count": soft["cpg_count"],
                "counts": soft["counts"].tolist(),
                "decay": soft["decay_rate"].tolist(),
                "norm_counts": (soft["counts"] / max(soft["cpg_count"], 1)).tolist(),
                "norm_decay": (soft["decay_rate"] / max(soft["cpg_count"], 1)).tolist(),
            },
            "unmasked": {
                "count": unm["cpg_count"],
                "counts": unm["counts"].tolist(),
                "decay": unm["decay_rate"].tolist(),
                "norm_counts": (unm["counts"] / max(unm["cpg_count"], 1)).tolist(),
                "norm_decay": (unm["decay_rate"] / max(unm["cpg_count"], 1)).tolist(),
            }
        }
        data_payload["groups"].append(grp_data)

    json_str = json.dumps(data_payload)

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>CpG 1D DBSCAN Masking Dashboard — {chrom_name}</title>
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
            margin-bottom: 24px;
            box-shadow: 0 1px 3px rgba(0,0,0,0.05);
        }}
        .header-title {{
            font-size: 22px;
            font-weight: 700;
            margin: 0 0 8px 0;
            color: var(--text-primary);
        }}
        .header-subtitle {{
            font-size: 14px;
            color: var(--text-secondary);
            margin: 0 0 16px 0;
        }}
        .controls-row {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 16px;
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
            transition: all 0.2s ease;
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
            color: var(--text-primary);
        }}
        .row-badge {{
            font-size: 12px;
            font-weight: 500;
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
        <h1 class="header-title">12-Way CpG 1D DBSCAN Dynamics Dashboard</h1>
        <div class="header-subtitle">
            Chromosome: <strong>{chrom_name}</strong> | Epsilon Range: <strong>1–{args.max_eps} bp</strong> (1 bp steps) | min_pts: <strong>{args.min_pts}</strong>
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

    <div class="grid-container" id="dashboard-grid"></div>

    <script>
        const payload = {json_str};
        let currentMode = 'absolute';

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

            payload.groups.forEach((grp, idx) => {{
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
                    xaxis: {{
                        title: 'Epsilon (bp)',
                        gridcolor: '#f1f5f9',
                        zerolinecolor: '#cbd5e1'
                    }}
                }};

                const layoutLeft = {{
                    ...layoutBase,
                    title: {{ text: isNorm ? 'Normalized Decay Rate (N / N₀)' : 'Cluster Count Decay N(E)', font: {{ size: 12, color: '#475569' }} }},
                    yaxis: {{
                        title: isNorm ? 'N / N₀' : 'Clusters (N)',
                        gridcolor: '#f1f5f9',
                        zerolinecolor: '#cbd5e1',
                        range: isNorm ? [0, 1.05] : undefined
                    }}
                }};

                const layoutRight = {{
                    ...layoutBase,
                    title: {{ text: isNorm ? 'Normalized Velocity (-dN/dE / N₀)' : 'Merging Velocity (-dN/dE)', font: {{ size: 12, color: '#475569' }} }},
                    yaxis: {{
                        title: isNorm ? 'Merged / N₀' : 'Merged / bp',
                        gridcolor: '#f1f5f9',
                        zerolinecolor: '#cbd5e1'
                    }}
                }};

                const config = {{ responsive: true, displayModeBar: false }};

                Plotly.newPlot(`plot-left-${{idx}}`, [traceLeftSoft, traceLeftUnm], layoutLeft, config);
                Plotly.newPlot(`plot-right-${{idx}}`, [traceRightSoft, traceRightUnm], layoutRight, config);
            }});
        }}

        renderGrid();
    </script>
</body>
</html>
"""

    with open(out_html_path, "w") as f:
        f.write(html_content)

    print(f"\nInteractive HTML Dashboard saved to: {out_html_path}")


def main():
    parser = argparse.ArgumentParser(description="Full 12-Way DBSCAN Masking Interactive HTML Dashboard")
    parser.add_argument("-i", "--fasta", help="Input FASTA path")
    parser.add_argument("--cpgi", default=os.path.join(DEFAULT_ANNOT_DIR, "cpgIslands_chr1_hg38.bed"), help="CpG Islands BED")
    parser.add_argument("--repeats", default=os.path.join(DEFAULT_ANNOT_DIR, "repeats_chr1_hg38.bed"), help="Repeats BED")
    parser.add_argument("-o", "--output_dir", default=DEFAULT_OUTPUT_DIR, help="Output directory")
    parser.add_argument("--max_eps", type=int, default=200, help="Max epsilon in bp")
    parser.add_argument("--step_eps", type=int, default=1, help="Epsilon step")
    parser.add_argument("--min_pts", type=int, default=1, help="Min points")

    args = parser.parse_args()

    fasta_path = resolve_fasta(args.fasta)

    chrom_name, cpg_all, cpg_upper = extract_cpg_positions(fasta_path)
    eps_range = np.arange(args.step_eps, args.max_eps + args.step_eps, args.step_eps)

    feature_groups = [
        {"title": "1. Raw / No BED Mask", "use_cpgi": False, "pad_cpgi": None, "use_repeats": False},
        {"title": "2. Cores Masked", "use_cpgi": True, "pad_cpgi": 0, "use_repeats": False},
        {"title": "3. Repeats Masked", "use_cpgi": False, "pad_cpgi": None, "use_repeats": True},
        {"title": "4. Cores + Repeats Masked", "use_cpgi": True, "pad_cpgi": 0, "use_repeats": True},
        {"title": "5. Cores + Shores (±2kb) + Repeats", "use_cpgi": True, "pad_cpgi": 2000, "use_repeats": True},
        {"title": "6. Cores + Shores + Shelves (±4kb) + Repeats", "use_cpgi": True, "pad_cpgi": 4000, "use_repeats": True},
    ]

    results = []
    print("\nComputing 12 conditions...")

    for grp in feature_groups:
        for is_soft in [True, False]:
            pos = cpg_upper.copy() if is_soft else cpg_all.copy()

            intervals = []
            if grp["use_cpgi"] and args.cpgi:
                intervals.extend(load_bed_intervals(args.cpgi, target_chrom=chrom_name, pad_bp=grp["pad_cpgi"]))
            if grp["use_repeats"] and args.repeats:
                intervals.extend(load_bed_intervals(args.repeats, target_chrom=chrom_name, pad_bp=0))

            if intervals:
                merged = merge_intervals(intervals)
                pos = mask_positions(pos, merged)

            counts, decay_rate = compute_sweep(pos, eps_range, min_pts=args.min_pts)

            results.append({
                "group_title": grp["title"],
                "is_soft": is_soft,
                "cpg_count": len(pos),
                "counts": counts,
                "decay_rate": decay_rate
            })

    os.makedirs(args.output_dir, exist_ok=True)
    out_html = os.path.join(args.output_dir, f"{chrom_name}_cpg_sweep_12way_dashboard.html")

    print("Generating Interactive HTML Dashboard...")
    build_html_report(feature_groups, results, eps_range, args, chrom_name, out_html)


if __name__ == "__main__":
    main()
