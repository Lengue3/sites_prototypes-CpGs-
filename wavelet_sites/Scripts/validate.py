#!/usr/bin/env python3
import os
import sys
import gzip
import glob
import time
import argparse
import numpy as np
import pandas as pd

BED_DIR = "Results/BED_Features"
ANNOTATION_DIR = "Results/Annotations"

UCSC_CGI_URL = "http://hgdownload.soe.ucsc.edu/goldenPath/hg38/database/cpgIslandExt.txt.gz"
UCSC_RMSK_URL = "http://hgdownload.soe.ucsc.edu/goldenPath/hg38/database/rmsk.txt.gz"

# Order matters for ties in the exclusive assignment: Peak > Hill > Desert > Gap
CLASS_ORDER = [("Peaks", "CpG_Peak"), ("Hills", "CpG_Hill"),
               ("Deserts", "CpG_Desert"), ("Gaps", "CpG_Gap")]


def load_annotations(target_chrom="chr1"):
    """
    Loads UCSC CpG Islands and Alu elements for target_chrom using minimal RAM.
    """
    import urllib.request
    os.makedirs(ANNOTATION_DIR, exist_ok=True)
    cgi_gz = os.path.join(ANNOTATION_DIR, "cpgIslandExt.txt.gz")
    rmsk_gz = os.path.join(ANNOTATION_DIR, "rmsk.txt.gz")

    if not os.path.exists(cgi_gz):
        print("Downloading UCSC CpG Islands...")
        urllib.request.urlretrieve(UCSC_CGI_URL, cgi_gz)

    if not os.path.exists(rmsk_gz):
        print("Downloading UCSC RepeatMasker...")
        urllib.request.urlretrieve(UCSC_RMSK_URL, rmsk_gz)

    # 1. Parse CpG Islands (Only chrom, start, end)
    cgi_starts, cgi_ends = [], []
    with gzip.open(cgi_gz, 'rt') as f:
        for line in f:
            parts = line.rstrip('\n').split('\t')
            if parts[1] == target_chrom:
                cgi_starts.append(int(parts[2]))
                cgi_ends.append(int(parts[3]))

    # 2. Parse Alu elements (Only chrom, start, end where family/name == Alu)
    alu_starts, alu_ends = [], []
    with gzip.open(rmsk_gz, 'rt') as f:
        for line in f:
            parts = line.rstrip('\n').split('\t')
            if len(parts) > 12 and parts[5] == target_chrom:
                if parts[12] == 'Alu' or 'Alu' in parts[10]:
                    alu_starts.append(int(parts[6]))
                    alu_ends.append(int(parts[7]))

    return (
        np.array(cgi_starts, dtype=np.int32), np.array(cgi_ends, dtype=np.int32),
        np.array(alu_starts, dtype=np.int32), np.array(alu_ends, dtype=np.int32)
    )


def fast_overlap_mask(query_starts, query_ends, target_starts, target_ends):
    """
    Ultra-fast RAM-efficient binary search interval overlap detector.
    Returns a boolean mask of length len(query_starts) indicating if each
    query interval overlaps at least one target interval.
    """
    if len(query_starts) == 0 or len(target_starts) == 0:
        return np.zeros(len(query_starts), dtype=bool)

    # Sort target intervals by start position
    sort_idx = np.argsort(target_starts)
    ts = target_starts[sort_idx]
    te = target_ends[sort_idx]

    # Precompute running maximum end coordinate for O(1) query bound check
    max_te = np.concatenate(([-1], np.maximum.accumulate(te)))

    # Find candidates where target_start < query_end
    k_indices = np.searchsorted(ts, query_ends, side='left')

    # Overlap occurs if max target_end among candidates > query_start
    return max_te[k_indices] > query_starts


# ---------------------------------------------------------------------------
# Exclusive (one class per annotation) assignment
# ---------------------------------------------------------------------------
def _covered_before(x, s, e, cum):
    """
    Number of bp of the sorted, disjoint intervals [s, e) lying below coordinate x.
    cum[i] = total length of the first i intervals.
    """
    i = np.searchsorted(s, x, side='left')            # intervals starting before x
    over = np.maximum(0, e[np.maximum(i - 1, 0)] - x)  # only the last of them can cross x
    return cum[i] - np.where(i > 0, over, 0)


def overlap_bp_per_class(a_starts, a_ends, df_bed):
    """
    (n_annotations x n_classes) matrix: bp of each annotation overlapping each BED class.
    The BED classes are disjoint, so each row sums to at most the annotation length.
    """
    a_s = np.asarray(a_starts, dtype=np.int64)
    a_e = np.asarray(a_ends, dtype=np.int64)
    cols = []
    for _, name in CLASS_ORDER:
        sub = df_bed[df_bed['name'] == name].sort_values('start')
        if len(sub) == 0:
            cols.append(np.zeros(len(a_s), dtype=np.int64))
            continue
        s = sub['start'].values.astype(np.int64)
        e = sub['end'].values.astype(np.int64)
        cum = np.concatenate(([0], np.cumsum(e - s)))
        cols.append(_covered_before(a_e, s, e, cum) - _covered_before(a_s, s, e, cum))
    return np.vstack(cols).T


def evaluate_exclusive_assignment(ann_name, a_starts, a_ends, df_bed):
    """
    Assigns every annotation (CpG island / Alu) to the single BED class it overlaps
    most in bp (ties -> Peak > Hill > Desert > Gap), then reports finite statistics:
    the per-class percentages add up to 100%.
    """
    n = len(a_starts)
    print("\n" + "=" * 78)
    print(f" EXCLUSIVE ASSIGNMENT: {ann_name} (n = {n:,}) -> class with the largest bp overlap")
    print("=" * 78)
    if n == 0:
        print(" No annotations.")
        return None

    ov = overlap_bp_per_class(a_starts, a_ends, df_bed)
    length = np.asarray(a_ends, dtype=np.int64) - np.asarray(a_starts, dtype=np.int64)
    best = ov.argmax(axis=1)
    best[ov.max(axis=1) == 0] = -1                      # overlaps nothing in the BED

    n_none = int((best == -1).sum())
    if n_none == n:
        print(f" WARNING: none of the {n:,} {ann_name} overlap any BED interval, yet the BED partitions")
        print(" the whole chromosome. Check chromosome name / assembly / annotation columns.")
        print(f" First annotation coords: {int(a_starts[0])}-{int(a_ends[0])} | "
              f"min start {int(np.min(a_starts))} | max end {int(np.max(a_ends))}")
        return best

    print(f" {'class':<8}{'assigned':>12}{'% of ' + ann_name:>14}{'median frac in class':>22}"
          f"{'% of class intervals with >=1':>32}")
    for ci, (label, name) in enumerate(CLASS_ORDER):
        sel = best == ci
        if label == "Gaps" and not sel.any():
            continue
        sub = df_bed[df_bed['name'] == name]
        frac = np.median(ov[sel, ci] / length[sel]) if sel.any() else 0.0
        hit = fast_overlap_mask(sub['start'].values, sub['end'].values,
                                np.asarray(a_starts)[sel], np.asarray(a_ends)[sel])
        pct_int = (hit.sum() / len(sub) * 100) if len(sub) else 0.0
        print(f" {label:<8}{int(sel.sum()):>12,}{sel.sum() / n * 100:>13.2f}%{frac:>22.2f}"
              f"{pct_int:>31.2f}%")
    if n_none:
        print(f" {'(none)':<8}{n_none:>12,}{n_none / n * 100:>13.2f}%   (overlap no BED interval)")
    return best


# ---------------------------------------------------------------------------
# Legacy "any overlap" statistics (kept behind --any-overlap)
# ---------------------------------------------------------------------------
def evaluate_feature_overlap(feature_name, feat_starts, feat_ends, cgi_starts, cgi_ends, alu_starts, alu_ends):
    """
    Computes all 5 bidirectional statistics for a given feature type (Peak/Hill/Desert).
    """
    n_feat = len(feat_starts)
    n_cgi = len(cgi_starts)
    n_alu = len(alu_starts)

    if n_feat == 0:
        print(f"\n--- {feature_name.upper()} STATISTICS: No features found ---")
        return

    # 1. Overlap boolean masks
    cgi_in_feat = fast_overlap_mask(cgi_starts, cgi_ends, feat_starts, feat_ends)
    alu_in_feat = fast_overlap_mask(alu_starts, alu_ends, feat_starts, feat_ends)
    feat_in_cgi = fast_overlap_mask(feat_starts, feat_ends, cgi_starts, cgi_ends)
    feat_in_alu = fast_overlap_mask(feat_starts, feat_ends, alu_starts, alu_ends)
    feat_in_both = feat_in_cgi & feat_in_alu

    # 2. Percentage calculations
    pct_cgi_overlap = (np.sum(cgi_in_feat) / n_cgi * 100) if n_cgi > 0 else 0.0
    pct_alu_overlap = (np.sum(alu_in_feat) / n_alu * 100) if n_alu > 0 else 0.0
    pct_feat_cgi = (np.sum(feat_in_cgi) / n_feat * 100)
    pct_feat_alu = (np.sum(feat_in_alu) / n_feat * 100)
    pct_feat_both = (np.sum(feat_in_both) / n_feat * 100)

    print(f"\n" + "="*65)
    print(f" FULL OVERLAP STATISTICS: {feature_name.upper()} (Count: {n_feat:,})")
    print("="*65)
    print(f" 1. % of Islands overlapping {feature_name:<7} : {pct_cgi_overlap:>6.2f}%  ({np.sum(cgi_in_feat):,}/{n_cgi:,})")
    print(f" 2. % of Alu overlapping {feature_name:<11} : {pct_alu_overlap:>6.2f}%  ({np.sum(alu_in_feat):,}/{n_alu:,})")
    print(f" 3. % of {feature_name:<8} overlapping Islands : {pct_feat_cgi:>6.2f}%  ({np.sum(feat_in_cgi):,}/{n_feat:,})")
    print(f" 4. % of {feature_name:<8} overlapping Alu     : {pct_feat_alu:>6.2f}%  ({np.sum(feat_in_alu):,}/{n_feat:,})")
    print(f" 5. % of {feature_name:<8} overlapping BOTH    : {pct_feat_both:>6.2f}%  ({np.sum(feat_in_both):,}/{n_feat:,})")


def main():
    start_time = time.time()

    parser = argparse.ArgumentParser()
    parser.add_argument("bed", nargs="?", help="*_cpg_all_features.bed (default: first one in Results/BED_Features)")
    parser.add_argument("--any-overlap", action="store_true",
                        help="also print the legacy any-overlap statistics")
    args = parser.parse_args()

    # 1. Locate BED file
    if args.bed:
        bed_path = args.bed
    else:
        bed_all = glob.glob(os.path.join(BED_DIR, "*cpg_all_features.bed"))
        if not bed_all:
            print(f"Error: Could not find '*cpg_all_features.bed' in '{BED_DIR}'.")
            sys.exit(1)
        bed_path = sorted(bed_all)[0]

    # 2. Load Wavelet Features BED (chrom, start, end, name only, to save memory)
    df_bed = pd.read_csv(bed_path, sep='\t', header=None, usecols=[0, 1, 2, 3],
                         names=['chrom', 'start', 'end', 'name'])
    # Chromosome name comes from the BED itself (filename parsing breaks on names with '_')
    chrom_name = str(df_bed['chrom'].iloc[0])

    # 3. Load UCSC Annotations
    cgi_s, cgi_e, alu_s, alu_e = load_annotations(target_chrom=chrom_name)
    print(f"Loaded annotations for {chrom_name}: {len(cgi_s):,} CpG Islands | {len(alu_s):,} Alu elements")

    # 4. Exclusive assignment: every island / Alu goes to ONE class (largest bp overlap)
    evaluate_exclusive_assignment("Islands", cgi_s, cgi_e, df_bed)
    evaluate_exclusive_assignment("Alu", alu_s, alu_e, df_bed)

    # 5. Optional legacy any-overlap statistics (assembly-gap records are not evaluated)
    if args.any_overlap:
        for label, name in CLASS_ORDER[:3]:
            sub = df_bed[df_bed['name'] == name]
            evaluate_feature_overlap(label, sub['start'].values, sub['end'].values,
                                     cgi_s, cgi_e, alu_s, alu_e)

    print("\n" + "="*65)
    print(f"Execution completed in {time.time() - start_time:.2f} seconds.")


if __name__ == "__main__":
    main()
