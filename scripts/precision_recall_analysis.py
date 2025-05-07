# Directory: working_data/scripts/precision_recall_analysis.py
import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_recall_curve,
    average_precision_score,
    classification_report,
    confusion_matrix
)

# --------------------
# Record start time for performance monitoring
# --------------------
start_time = time.time()

# --------------------
# 1) Load data
# --------------------
aggregated_file = os.path.join("..", "working_data", "data", "aggregated_data.csv")
df = pd.read_csv(aggregated_file)
sequences = df['sequence']
labels = (df['relevance'] > 0).astype(int)
print(f"Data loaded. Total samples: {len(df)}")
print(f"Binding samples: {labels.sum()}, Non-binding: {len(df)-labels.sum()}\n")

# --------------------
# 2) Load the saved model and vectorizer
# --------------------
model_path = os.path.join("..", "working_data", "models", "kmer_logreg_model.pkl")
vec_path = os.path.join("..", "working_data", "models", "kmer_vectorizer.pkl")
model = joblib.load(model_path)
vectorizer = joblib.load(vec_path)
print(f"Model loaded from: {model_path}")
print(f"Vectorizer loaded from: {vec_path}" )

# --------------------
# 3) Re-split data (same as training)
# --------------------
X = vectorizer.transform(sequences)
X_train, X_test, y_train, y_test = train_test_split(
    X, labels, test_size=0.2, stratify=labels, random_state=42
)
print(f"Train samples: {X_train.shape[0]}, Test samples: {X_test.shape[0]}\n")

# --------------------
# 4) Predict probabilities
# --------------------
y_probs_test = model.predict_proba(X_test)[:, 1]
y_probs_train = model.predict_proba(X_train)[:, 1]

# --------------------
# 5) Compute Precision-Recall Curve
# --------------------
precisions, recalls, thresholds = precision_recall_curve(y_test, y_probs_test)
avg_prec = average_precision_score(y_test, y_probs_test)
print(f"Average Precision (area under PR curve): {avg_prec:.3f}")

# Plot the Precision-Recall curve
plt.figure(figsize=(6,4))
plt.plot(recalls, precisions, label="Precision-Recall Curve")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title(f"Precision-Recall Curve (AP = {avg_prec:.3f})")
plt.legend()
pr_plot_path = os.path.join("..", "working_data", "plots", "precision_recall_curve.png")
plt.savefig(pr_plot_path)
print(f"Precision-Recall curve saved to: {pr_plot_path}")
plt.show()

# --------------------
# 6) Find threshold for desired precision
# --------------------
DESIRED_PRECISION = 0.70  # Adjust this to your desired precision (e.g., 0.80)
idx = np.where(precisions >= DESIRED_PRECISION)[0]

if len(idx) == 0:
    print(f"No threshold found that yields precision >= {DESIRED_PRECISION}")
    threshold_for_desired_prec = 0.5
else:
    chosen_idx = idx[0] - 1
    if chosen_idx < 0:
        threshold_for_desired_prec = thresholds[0]
    else:
        threshold_for_desired_prec = thresholds[chosen_idx]
    print(f"\nThreshold for at least {DESIRED_PRECISION*100:.0f}% precision: {threshold_for_desired_prec:.3f}")
    print(f"Precision at that point: {precisions[idx[0]]:.3f}, Recall: {recalls[idx[0]]:.3f}\n")

# --------------------
# 7) Evaluate at the chosen threshold on Test and Train
# --------------------
# Test set evaluation
y_pred_test = (y_probs_test >= threshold_for_desired_prec).astype(int)
print(f"Classification report & confusion matrix on TEST at threshold={threshold_for_desired_prec:.3f}")
print(classification_report(y_test, y_pred_test, target_names=["Non-binding", "Binding"]))
cm_test = confusion_matrix(y_test, y_pred_test)

# Plot confusion matrix for test
plt.figure(figsize=(5,4))
sns.heatmap(cm_test, annot=True, fmt="d", cmap="Blues", cbar=False,
            xticklabels=["Pred 0","Pred 1"], yticklabels=["Actual 0","Actual 1"])
plt.title(f"Confusion Matrix (Test @ {DESIRED_PRECISION*100:.0f}% prec)")
plt.xlabel("Predicted")
plt.ylabel("Actual")
cm_test_path = os.path.join("..", "working_data", "plots", f"confusion_matrix_test_{int(DESIRED_PRECISION*100)}p.png")
plt.savefig(cm_test_path)
print(f"Test confusion matrix saved to: {cm_test_path}")
plt.show()

# Train set evaluation
y_pred_train = (y_probs_train >= threshold_for_desired_prec).astype(int)
print(f"Classification report & confusion matrix on TRAIN at threshold={threshold_for_desired_prec:.3f}\n")
print(classification_report(y_train, y_pred_train, target_names=["Non-binding", "Binding"]))
cm_train = confusion_matrix(y_train, y_pred_train)

# Plot confusion matrix for train
plt.figure(figsize=(5,4))
sns.heatmap(cm_train, annot=True, fmt="d", cmap="Blues", cbar=False,
            xticklabels=["Pred 0","Pred 1"], yticklabels=["Actual 0","Actual 1"])
plt.title(f"Confusion Matrix (Train @ {DESIRED_PRECISION*100:.0f}% prec)")
plt.xlabel("Predicted")
plt.ylabel("Actual")
cm_train_path = os.path.join("..", "working_data", "plots", f"confusion_matrix_train_{int(DESIRED_PRECISION*100)}p.png")
plt.savefig(cm_train_path)
print(f"Train confusion matrix saved to: {cm_train_path}")
plt.show()

# --------------------
# Runtime
# --------------------
elapsed = time.time() - start_time
print(f"Full precision-recall analysis completed in {elapsed:.2f} seconds.")
