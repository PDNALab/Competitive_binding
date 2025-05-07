# Directory: working_data/scripts
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

# Define the 20 standard amino acids and create a mapping to integers.
# 0 is reserved for padding/unknown tokens.
aa_list = list("ACDEFGHIKLMNPQRSTVWY")
aa_to_int = {aa: idx + 1 for idx, aa in enumerate(aa_list)}

def encode_sequence(seq):
    """
    Encode a protein sequence as a list of integers using the aa_to_int mapping.
    If an unknown amino acid is found, it is mapped to 0.
    """
    return [aa_to_int.get(aa, 0) for aa in seq]

# Path to the aggregated CSV file
aggregated_file = os.path.join("..", "working_data", "data", "aggregated_data.csv")

# Load the aggregated data
df = pd.read_csv(aggregated_file)
print("Loaded aggregated data with shape:", df.shape)

# Encode each sequence
df['encoded_sequence'] = df['sequence'].apply(encode_sequence)

# Convert list of encoded sequences to a numpy array.
# Each sequence should be of length 25.
X = np.array(df['encoded_sequence'].tolist())
y = df['binding'].values

# Split into training and testing sets (80% training, 20% testing), stratified by binding label.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

print("Encoding complete.")
print("Training set shape:", X_train.shape)
print("Testing set shape:", X_test.shape)
