# Directory: working_data/scripts/threshold_analysis.py
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_recall_curve, roc_curve, auc

# --------------------
# 1) Load data
# --------------------
aggregated_file = os.path.join("..", "working_data", "data", "aggregated_data.csv")
df = pd.read_csv(aggregated_file)
sequences = df['sequence']
labels = (df['relevance'] > 0).astype(int)
print(f"Data loaded. Total: {len(df)}, Bind: {labels.sum()}, Non-bind: {len(df)-labels.sum()}")

# --------------------
# 2) Load model and vectorizer
# --------------------
model = joblib.load(os.path.join("..", "working_data", "models", "kmer_logreg_model.pkl"))
vectorizer = joblib.load(os.path.join("..", "working_data", "models", "kmer_vectorizer.pkl"))

# --------------------
# 3) Split into train/test
# --------------------
X = vectorizer.transform(sequences)
_, X_test, _, y_test = train_test_split(
    X, labels, test_size=0.2, stratify=labels, random_state=42
)
print(f"Test set size: {X_test.shape[0]}")

# --------------------
# 4) Predict probabilities
# --------------------
probs = model.predict_proba(X_test)[:,1]

# --------------------
# 5) Precision-Recall data
# --------------------
precisions, recalls, thresholds_pr = precision_recall_curve(y_test, probs)
# thresholds_pr has length len(precisions)-1

# --------------------
# 6) ROC data for Youden's threshold (optional)
# --------------------
fpr, tpr, thresholds_roc = roc_curve(y_test, probs)
j_scores = tpr - fpr
youden_idx = np.argmax(j_scores)
youden_thr = thresholds_roc[youden_idx]
roc_auc = auc(fpr, tpr)
print(f"Youden's threshold={youden_thr:.3f}, AUC={roc_auc:.3f}")

# --------------------
# 7) Plot Precision & Recall vs Threshold
# --------------------
plt.figure(figsize=(6,4))
plt.scatter(thresholds_pr, precisions[1:], label='Precision', s=20)
plt.scatter(thresholds_pr, recalls[1:], label='Recall', s=20)
# Highlight Youden threshold:
plt.axvline(youden_thr, color='red', linestyle='--', label=f"Youden Thr={youden_thr:.3f}")
plt.xlabel('Threshold')
plt.ylabel('Score')
plt.title('Precision and Recall vs. Threshold')
plt.legend()

plots_dir = os.path.join("..", "working_data", "plots")
os.makedirs(plots_dir, exist_ok=True)
plot_path = os.path.join(plots_dir, "threshold_vs_pr.png")
plt.savefig(plot_path)
print(f"Threshold vs PR scatter saved to: {plot_path}")
plt.show()
