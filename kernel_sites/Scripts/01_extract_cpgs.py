from pathlib import Path
import numpy as np

def extract_cpgs():
    script_dir = Path(__file__).parent
    fasta_path = script_dir / "../../Input/chr1.fa"
    output_dir = script_dir / "../Output"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Reading FASTA from: {fasta_path.resolve()}")
    
    seq_chunks = []
    with open(fasta_path, 'r') as f:
        for line in f:
            if not line.startswith('>'):
                seq_chunks.append(line.strip().upper())
                
    full_seq = "".join(seq_chunks)
    del seq_chunks  # Free memory
    
    print(f"Chromosome 1 sequence length: {len(full_seq):,} bp")
    
    # Vectorized ASCII match: 'C' = 67, 'G' = 71
    arr = np.frombuffer(full_seq.encode('ascii'), dtype=np.uint8)
    c_mask = (arr[:-1] == 67)
    g_mask = (arr[1:] == 71)
    
    # 1-based coordinate of the 'C' in each CpG site
    cpg_positions = np.where(c_mask & g_mask)[0] + 1
    
    print(f"Extracted {len(cpg_positions):,} CpG sites.")
    
    out_file = output_dir / "chr1_cpg_positions.npy"
    np.save(out_file, cpg_positions)
    print(f"Saved CpG positions to: {out_file.resolve()}")

if __name__ == "__main__":
    extract_cpgs()
