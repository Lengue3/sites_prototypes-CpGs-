#!/usr/bin/env python3
import os
import glob

def build_simple_dashboard(results_dir="Results", output_file="cpg_dashboard.html"):
    print(f"Scanning '{results_dir}' for plots...")
    
    png_files = glob.glob(os.path.join(results_dir, "**", "*.png"), recursive=True)

    if not png_files:
        print(f"No PNG files found in '{results_dir}'. Please check directory path.")
        return

    # Map structure: chrom_map[chrom][species] = rel_path
    chrom_map = {}
    all_species = set()

    for p in png_files:
        rel_path = os.path.relpath(p, start=os.path.dirname(output_file) or ".")
        filename = os.path.basename(p)
        
        parts = filename.split("_")
        if len(parts) >= 2:
            sp = parts[0]
            chrom = parts[1].replace("chr", "")
            all_species.add(sp)

            if chrom not in chrom_map:
                chrom_map[chrom] = {}
            chrom_map[chrom][sp] = rel_path

    # Canonical chromosome sort key (1..22, X, Y)
    def chrom_sort_key(c):
        if c.isdigit():
            return (0, int(c))
        elif c.upper() == 'X':
            return (1, 0)
        elif c.upper() == 'Y':
            return (1, 1)
        return (2, c)

    sorted_chroms = sorted(chrom_map.keys(), key=chrom_sort_key)
    sorted_species = sorted(list(all_species))

    # Generate clean HTML
    html_lines = [
        "<!DOCTYPE html>",
        "<html lang='en'>",
        "<head>",
        "  <meta charset='utf-8'>",
        "  <title>CpG Dynamics - Per Chromosome Comparison</title>",
        "  <style>",
        "    body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; background: #f1f5f9; color: #0f172a; margin: 0; padding: 24px; }",
        "    h1 { text-align: center; color: #1e293b; margin-bottom: 32px; font-size: 1.8rem; }",
        "    .chrom-section { background: #ffffff; border: 1px solid #cbd5e1; border-radius: 10px; padding: 20px; margin-bottom: 28px; box-shadow: 0 2px 4px rgba(0,0,0,0.04); }",
        "    .chrom-title { font-size: 1.3rem; font-weight: 700; color: #2563eb; border-bottom: 2px solid #e2e8f0; padding-bottom: 10px; margin-top: 0; margin-bottom: 16px; }",
        "    .species-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 16px; }",
        "    .species-card { border: 1px solid #e2e8f0; border-radius: 8px; padding: 12px; background: #f8fafc; }",
        "    .species-name { font-weight: 700; font-size: 1rem; color: #334155; margin-bottom: 8px; }",
        "    .species-card img { width: 100%; height: auto; border-radius: 6px; display: block; border: 1px solid #cbd5e1; }",
        "  </style>",
        "</head>",
        "<body>",
        "  <h1>CpG Dynamics: Per-Chromosome Cross-Species Comparison</h1>"
    ]

    for chrom in sorted_chroms:
        html_lines.append("  <div class='chrom-section'>")
        html_lines.append(f"    <div class='chrom-title'>Chromosome {chrom}</div>")
        html_lines.append("    <div class='species-grid'>")
        
        for sp in sorted_species:
            if sp in chrom_map[chrom]:
                img_path = chrom_map[chrom][sp]
                html_lines.append("      <div class='species-card'>")
                html_lines.append(f"        <div class='species-name'>{sp}</div>")
                html_lines.append(f"        <img src='{img_path}' alt='{sp} Chromosome {chrom}' loading='lazy'>")
                html_lines.append("      </div>")
        
        html_lines.append("    </div>")
        html_lines.append("  </div>")

    html_lines.extend([
        "</body>",
        "</html>"
    ])

    with open(output_file, "w", encoding="utf-8") as f:
        f.write("\n".join(html_lines))

    print(f"🎉 Simple dashboard created: {os.path.abspath(output_file)}")

if __name__ == "__main__":
    build_simple_dashboard()
