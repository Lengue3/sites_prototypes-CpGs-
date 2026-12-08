import gzip
from pathlib import Path
import pandas as pd

def parse_chr1_cpg_islands():
    script_dir = Path(__file__).parent
    input_dir = (script_dir / "../../Input").resolve()
    
    gz_file = input_dir / "cpgIslandExt.txt.gz"
    out_file = input_dir / "chr1_cpg_islands.tsv"
    
    if not gz_file.exists():
        raise FileNotFoundError(f"Could not find {gz_file}. Please ensure cpgIslandExt.txt.gz is in Input/")

    print(f"Parsing Chromosome 1 CpG Islands directly from compressed file: {gz_file.name}...")
    
    records = []
    # UCSC cpgIslandExt columns:
    # 0: bin | 1: chrom | 2: chromStart | 3: chromEnd | 4: name | 5: length | 6: cpgNum | 7: gcNum | 8: perCpg | 9: perGc | 10: obsExp
    with gzip.open(gz_file, 'rt') as f:
        for line in f:
            parts = line.strip().split('\t')
            if parts[1] == 'chr1':
                start = int(parts[2])
                end = int(parts[3])
                midpoint = (start + end) // 2
                records.append({
                    'chrom': 'chr1',
                    'start': start,
                    'end': end,
                    'midpoint': midpoint,
                    'length': int(parts[5]),
                    'cpg_count': int(parts[6]),
                    'gc_percent': float(parts[9])
                })
                
    df = pd.DataFrame(records)
    df.to_csv(out_file, sep='\t', index=False)
    
    print(f"Extracted {len(df):,} CpG Islands for Chr1.")
    print(f"Saved processed midpoints to: {out_file.resolve()}")

if __name__ == "__main__":
    parse_chr1_cpg_islands()
