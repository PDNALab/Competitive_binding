# Directory: working_data/scripts/data_loader.py
import os
import pandas as pd

def load_folder_data(folder_path):
    """
    Load combined.txt and output_sequences.txt from a given folder.
    Parses sequence names, sequences, and all binding tests (after seq_id).
    Returns a DataFrame with columns:
      - seq_id: original sequence identifier (e.g., Seq1)
      - binding_test_1..binding_test_N: binary flags for each test
      - sequence: amino acid string
      - relevance: sum of binding flags
    """
    combined_file = os.path.join(folder_path, "combined.txt")
    seq_file = os.path.join(folder_path, "output_sequences.txt")

    # Read combined.txt: whitespace-delimited, no header
    try:
        combined_df = pd.read_csv(combined_file, sep="\s+", header=None, dtype=str)
    except Exception as e:
        print(f"Error reading combined.txt in {folder_path}: {e}")
        return None

    # Read output_sequences.txt: whitespace-delimited, no header
    try:
        seq_df = pd.read_csv(seq_file, sep="\s+", header=None, dtype=str)
    except Exception as e:
        print(f"Error reading output_sequences.txt in {folder_path}: {e}")
        return None

    # Align number of rows
    n_rows = min(len(combined_df), len(seq_df))
    if n_rows == 0:
        return None
    combined_df = combined_df.iloc[:n_rows].reset_index(drop=True)
    seq_df = seq_df.iloc[:n_rows].reset_index(drop=True)

    # Assign column names for binding tests
    combined_df.columns = ['seq_id'] + [f'binding_test_{i+1}' for i in range(combined_df.shape[1]-1)]
    # Convert Y/N to 1/0
    for col in combined_df.columns[1:]:
        combined_df[col] = combined_df[col].str.upper().map({'Y': 1, 'N': 0}).fillna(0).astype(int)

    # Sequence data: assume second column contains sequence
    if seq_df.shape[1] >= 2:
        seq_df.columns = ['seq_id', 'sequence'] + [f'extra_{i}' for i in range(seq_df.shape[1]-2)]
    else:
        seq_df.columns = ['seq_id', 'sequence']

    # Merge
    merged = pd.merge(combined_df, seq_df[['seq_id', 'sequence']], on='seq_id', how='inner')
    # Compute relevance
    test_cols = [c for c in merged.columns if c.startswith('binding_test_')]
    merged['relevance'] = merged[test_cols].sum(axis=1)

    return merged


# ----------------------------------
# Basic loader tests
# ----------------------------------
if __name__ == '__main__':
    import sys
    base_dir = os.path.join('..', 'final_data')
    folders = [f for f in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, f))]
    errors = 0
    for folder in folders:
        path = os.path.join(base_dir, folder)
        df = load_folder_data(path)
        if df is None:
            print(f"Warning: no data loaded for {folder}")
            continue
        # Test 1: sequence length
        if not df['sequence'].str.len().eq(25).all():
            print(f"Error: sequence length mismatch in {folder}")
            errors += 1
        # Test 2: binding flags binary
        for col in [c for c in df.columns if c.startswith('binding_test_')]:
            if not df[col].isin([0,1]).all():
                print(f"Error: non-binary values in {col} of {folder}")
                errors += 1
        # Test 3: seq_id format
        if not df['seq_id'].str.match(r'^Seq\d+').all():
            print(f"Error: unexpected seq_id format in {folder}")
            errors += 1

    if errors == 0:
        print("All data_loader tests passed successfully.")
    else:
        print(f"Data_loader encountered {errors} errors.")
