# Directory: working_data/scripts/unseen_data_evaluation.py
import os
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

# --------------------
# 1) Identify problematic folders and aggregate data
# --------------------
final_data_dir = os.path.join("..", "final_data")
folders = [f for f in os.listdir(final_data_dir) if os.path.isdir(os.path.join(final_data_dir, f))]
problem_folders = []
data_frames = []

for folder in folders:
    folder_path = os.path.join(final_data_dir, folder)
    combined_path = os.path.join(folder_path, "combined.txt")
    seq_path = os.path.join(folder_path, "output_sequences.txt")
    try:
        combined_df = pd.read_csv(combined_path, sep="\s+", header=None, dtype=str)
        seq_df = pd.read_csv(seq_path, sep="\s+", header=None, dtype=str)
    except Exception:
        continue
    n = min(len(combined_df), len(seq_df))
    if len(combined_df) != len(seq_df):
        problem_folders.append(folder)
        combined_df = combined_df.iloc[:n].reset_index(drop=True)
        seq_df = seq_df.iloc[:n].reset_index(drop=True)
        # parse binding flags (first 5 columns)
        combined_df.columns = ["seq_id"] + [f"binding_test_{i+1}" for i in range(combined_df.shape[1]-1)]
        for col in combined_df.columns[1:]:
            combined_df[col] = combined_df[col].str.upper().map({'Y':1,'N':0}).fillna(0).astype(int)
        # parse sequence
        if seq_df.shape[1] >=2:
            seq_df.columns = ['seq_id', 'sequence'] + [f'extra_{i}' for i in range(seq_df.shape[1]-2)]
        else:
            seq_df.columns = ['seq_id','sequence']
        merged = pd.merge(combined_df, seq_df[['seq_id','sequence']], on='seq_id', how='inner')
        merged['relevance'] = merged[[c for c in merged.columns if c.startswith('binding_test_')]].sum(axis=1)
        data_frames.append(merged)

# aggregate
if not data_frames:
    print("No problematic folders found.")
    exit()

aggregate_df = pd.concat(data_frames, ignore_index=True)
print(f"Aggregated unseen data from {len(problem_folders)} folders: {len(aggregate_df)} samples.")

# --------------------
# 2) Load model and vectorizer
# --------------------
model = joblib.load(os.path.join("..","working_data","models","kmer_logreg_model.pkl"))
vectorizer = joblib.load(os.path.join("..","working_data","models","kmer_vectorizer.pkl"))

# --------------------
# 3) Transform and evaluate
# --------------------
X_unseen = vectorizer.transform(aggregate_df['sequence'])
y_true = (aggregate_df['relevance'] > 0).astype(int)
y_pred = model.predict(X_unseen)

# classification report
print("=== Evaluation on Unseen Problematic Folders ===")
print(classification_report(y_true, y_pred, target_names=["Non-binding","Binding"]))

# confusion matrix
cm = confusion_matrix(y_true, y_pred)
print("Confusion Matrix:")
print(cm)

# --------------------
# 4) Plot and save heatmap
# --------------------
plots_dir = os.path.join("..","working_data","plots")
os.makedirs(plots_dir, exist_ok=True)
plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
            xticklabels=["Pred Non-bind","Pred Bind"], yticklabels=["Actual Non-bind","Actual Bind"])
plt.title("Confusion Matrix: Unseen Problematic Folders")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
unseen_cm_path = os.path.join(plots_dir, "confusion_matrix_unseen_heatmap.png")
plt.savefig(unseen_cm_path)
print(f"Unseen data confusion heatmap saved to: {unseen_cm_path}")
plt.show()
