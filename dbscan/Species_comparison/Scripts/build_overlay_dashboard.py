#!/usr/bin/env python3
import os
import glob

def build_overlay_dashboard(results_dir="Results", output_file="overlay_dashboard.html"):
    print(f"Scanning '{results_dir}' for overlay plots...")
    
    overlay_files = sorted(glob.glob(os.path.join(results_dir, "**", "*_genome_overlay_comparison.png"), recursive=True))

    if not overlay_files:
        print(f"No overlay plots found in '{results_dir}'. Make sure to run Scripts/plot_overlays.py first.")
        return

    html_lines = [
        "<!DOCTYPE html>",
        "<html lang='en'>",
        "<head>",
        "  <meta charset='utf-8'>",
        "  <title>CpG Dynamics - Overlay Comparison Dashboard</title>",
        "  <style>",
        "    body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; background: #0f172a; color: #f8fafc; margin: 0; padding: 24px; }",
        "    .container { max-width: 1200px; margin: 0 auto; }",
        "    h1 { text-align: center; color: #38bdf8; margin-bottom: 6px; font-size: 2rem; }",
        "    p.subtitle { text-align: center; color: #94a3b8; margin-top: 0; margin-bottom: 32px; font-size: 0.95rem; }",
        "    .grid { display: flex; flex-direction: column; gap: 32px; }",
        "    .card { background: #1e293b; border: 1px solid #334155; border-radius: 12px; padding: 20px; box-shadow: 0 4px 6px -1px rgba(0,0,0,0.3); }",
        "    .card-header { display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid #334155; padding-bottom: 10px; margin-bottom: 16px; }",
        "    .card-title { font-size: 1.25rem; font-weight: 700; color: #f1f5f9; margin: 0; }",
        "    .card-tag { background: #0284c7; color: #ffffff; padding: 4px 12px; border-radius: 9999px; font-size: 0.8rem; font-weight: 600; }",
        "    .card img { width: 100%; height: auto; border-radius: 8px; display: block; border: 1px solid #475569; }",
        "  </style>",
        "</head>",
        "<body>",
        "  <div class='container'>",
        "    <h1>Cross-Chromosome Overlay Dashboard</h1>",
        "    <p class='subtitle'>Comparing absolute cluster counts (Left) vs normalized % decay profiles (Right) across all canonical chromosomes</p>",
        "    <div class='grid'>"
    ]

    for img_path in overlay_files:
        rel_path = os.path.relpath(img_path, start=os.path.dirname(output_file) or ".")
        species = os.path.basename(img_path).split("_")[0]
        
        html_lines.append("      <div class='card'>")
        html_lines.append("        <div class='card-header'>")
        html_lines.append(f"          <h2 class='card-title'>{species} Genome-Wide Dynamics</h2>")
        html_lines.append(f"          <span class='card-tag'>{species}</span>")
        html_lines.append("        </div>")
        html_lines.append(f"        <img src='{rel_path}' alt='{species} Overlay Plot' loading='lazy'>")
        html_lines.append("      </div>")

    html_lines.extend([
        "    </div>",
        "  </div>",
        "</body>",
        "</html>"
    ])

    with open(output_file, "w", encoding="utf-8") as f:
        f.write("\n".join(html_lines))

    print(f"🎉 Overlay dashboard generated: {os.path.abspath(output_file)}")

if __name__ == "__main__":
    build_overlay_dashboard()
