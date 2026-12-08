#!/usr/bin/env python3
import os
import sys
import gzip

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DBSCAN_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
INPUTS_DIR = os.path.join(DBSCAN_DIR, "Inputs")

SPECIES_SPECS = {
    "human": {
        "url": "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.fa.gz",
        "raw_file": os.path.join(INPUTS_DIR, "hg38.fa.gz"),
        "out_file": os.path.join(INPUTS_DIR, "human_autosomes.fa.gz"),
        "chroms": {f"chr{i}" for i in range(1, 23)},
        "expected_count": 22
    },
    "mouse": {
        "url": "https://hgdownload.soe.ucsc.edu/goldenPath/mm39/bigZips/mm39.fa.gz",
        "raw_file": os.path.join(INPUTS_DIR, "mm39.fa.gz"),
        "out_file": os.path.join(INPUTS_DIR, "mouse_autosomes.fa.gz"),
        "chroms": {f"chr{i}" for i in range(1, 20)},
        "expected_count": 19
    },
    "macaque": {
        "url": "https://hgdownload.soe.ucsc.edu/goldenPath/rheMac10/bigZips/rheMac10.fa.gz",
        "raw_file": os.path.join(INPUTS_DIR, "rheMac10.fa.gz"),
        "out_file": os.path.join(INPUTS_DIR, "macaque_autosomes.fa.gz"),
        "chroms": {f"chr{i}" for i in range(1, 21)},
        "expected_count": 20
    }
}


def download_file(url, dest_path):
    print(f"Downloading {os.path.basename(dest_path)} from UCSC...")
    cmd = f"curl -C - -L -o '{dest_path}' '{url}'"
    res = os.system(cmd)
    if res != 0 or not os.path.exists(dest_path):
        raise RuntimeError(f"Failed to download {url}")


def filter_autosomes(raw_gz, out_gz, valid_chroms):
    print(f"Filtering autosomes: {os.path.basename(raw_gz)} -> {os.path.basename(out_gz)}...")
    found_chroms = set()

    with gzip.open(raw_gz, 'rt') as fin, gzip.open(out_gz, 'wt') as fout:
        keep = False
        for line in fin:
            if line.startswith('>'):
                header = line[1:].split()[0]
                chrom = header if header.startswith('chr') else f"chr{header}"
                if chrom in valid_chroms:
                    keep = True
                    found_chroms.add(chrom)
                    fout.write(f">{chrom}\n")
                else:
                    keep = False
            elif keep:
                fout.write(line)

    return found_chroms


def main():
    os.makedirs(INPUTS_DIR, exist_ok=True)

    for sp_key, spec in SPECIES_SPECS.items():
        print(f"\n==========================================")
        print(f" Preparing {sp_key.capitalize()} Genome Sequence")
        print(f"==========================================")

        if not os.path.exists(spec["raw_file"]):
            download_file(spec["url"], spec["raw_file"])

        found = filter_autosomes(spec["raw_file"], spec["out_file"], spec["chroms"])
        print(f"  -> Extracted {len(found)} / {spec['expected_count']} autosomes.")

        if len(found) != spec["expected_count"]:
            missing = spec["chroms"] - found
            print(f"  [!] Missing chromosomes: {sorted(list(missing))}")
            print(f"  [!] Removing incomplete raw archive to force clean retry...")
            if os.path.exists(spec["raw_file"]):
                os.remove(spec["raw_file"])
            sys.exit(1)
        else:
            print(f"  [✓] Complete: All {spec['expected_count']} autosomes extracted successfully.")
            if os.path.exists(spec["raw_file"]):
                os.remove(spec["raw_file"])


if __name__ == "__main__":
    main()
