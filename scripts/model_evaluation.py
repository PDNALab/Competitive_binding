# Directory: working_data/scripts
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, 
    confusion_matrix, 
    roc_curve, 
    auc,
    precision_recall_curve
)
import tensorflow as tf

# --------------------
# 1) Define constants and utility functions
# --------------------
aa_list = list("ACDEFGHIKLMNPQRSTVWY")
aa_to_int = {aa: idx + 1 for idx, aa in enumerate(aa_list)}

def encode_sequence(seq):
    """
    Encode a protein sequence as a list of integers using the aa_to_int mapping.
    Unknown amino acids map to 0.
    """
    return [aa_to_int.get(aa, 0) for aa in seq]

# Paths
aggregated_file = os.path.join("..", "working_data", "data", "aggregated_data.csv")
model_path = os.path.join("..", "working_data", "models", "cnn_model_final.h5")
plots_dir = os.path.join("..", "working_data", "plots")
os.makedirs(plots_dir, exist_ok=True)

# --------------------
# 2) Load and encode data
# --------------------
df = pd.read_csv(aggregated_file)
df['encoded_sequence'] = df['sequence'].apply(encode_sequence)

X = np.array(df['encoded_sequence'].tolist())  # shape: (num_samples, 25)
y = df['binding'].values

# --------------------
# 3) Re-split data with the same parameters as training
# --------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
print("Data loaded. Train set:", X_train.shape, "Test set:", X_test.shape)

# --------------------
# 4) Load the final trained model
# --------------------
model = tf.keras.models.load_model(model_path)
print("Model loaded from:", model_path)

# --------------------
# 5) Evaluate on the test set (Threshold = 0.5)
# --------------------
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_acc:.4f}")

y_pred_probs = model.predict(X_test).ravel()
y_pred_05 = (y_pred_probs >= 0.5).astype(int)

report_05 = classification_report(y_test, y_pred_05, target_names=["Non-binding (0)", "Binding (1)"])
print("\nClassification Report (Threshold=0.5):")
print(report_05)

cm_05 = confusion_matrix(y_test, y_pred_05)
plt.figure(figsize=(5,4))
sns.heatmap(cm_05, annot=True, fmt="d", cmap="Blues", cbar=False,
            xticklabels=["Pred 0", "Pred 1"],
            yticklabels=["Actual 0", "Actual 1"])
plt.title("Confusion Matrix (Threshold=0.5)")
plt.xlabel("Predicted")
plt.ylabel("Actual")
cm_path_05 = os.path.join(plots_dir, "confusion_matrix_thresh_05.png")  # <-- NEW CODE
plt.savefig(cm_path_05)
print(f"Confusion matrix (0.5) plot saved to: {cm_path_05}")
plt.show()

# --------------------
# 6) ROC Curve
# --------------------
fpr, tpr, _ = roc_curve(y_test, y_pred_probs)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(5,4))
plt.plot(fpr, tpr, label=f"ROC curve (AUC = {roc_auc:.3f})")
plt.plot([0, 1], [0, 1], 'r--', label="Random guess")
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Receiver Operating Characteristic")
plt.legend(loc="lower right")
roc_path = os.path.join(plots_dir, "roc_curve.png")
plt.savefig(roc_path)
print(f"ROC curve plot saved to: {roc_path}")
plt.show()

# --------------------
# 7) Precision-Recall Curve & Threshold Tuning
# --------------------
precisions, recalls, thresholds = precision_recall_curve(y_test, y_pred_probs)
f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-8)

best_idx = np.argmax(f1_scores)
best_threshold = thresholds[best_idx] if best_idx < len(thresholds) else 0.5
print(f"\nBest threshold for max F1: {best_threshold:.3f}")
print(f"Precision: {precisions[best_idx]:.3f}, Recall: {recalls[best_idx]:.3f}, F1: {f1_scores[best_idx]:.3f}")

desired_precision = 0.70
precision_threshold_idx = np.where(precisions >= desired_precision)[0]
if len(precision_threshold_idx) > 0:
    chosen_idx = precision_threshold_idx[0]
    if chosen_idx == 0:
        chosen_threshold = 1.0
    else:
        chosen_threshold = thresholds[chosen_idx - 1]
    print(f"\nThreshold for ~{desired_precision*100:.0f}% precision: {chosen_threshold:.3f}")
    print(f"Precision: {precisions[chosen_idx]:.3f}, Recall: {recalls[chosen_idx]:.3f}, F1: {f1_scores[chosen_idx]:.3f}")
else:
    chosen_threshold = None
    print(f"\nNo threshold found that yields precision >= {desired_precision}")

plt.figure(figsize=(6,4))
plt.plot(recalls, precisions, label="Precision-Recall Curve")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve")
plt.legend()
pr_curve_path = os.path.join(plots_dir, "precision_recall_curve.png")
plt.savefig(pr_curve_path)
print(f"Precision-Recall curve saved to: {pr_curve_path}")
plt.show()

# --------------------
# 8) Evaluate with best_threshold for max F1
# --------------------
print("\n--- Evaluating at best F1 threshold ---")  # <-- NEW CODE
y_pred_bestF1 = (y_pred_probs >= best_threshold).astype(int)  # <-- NEW CODE
report_bestF1 = classification_report(y_test, y_pred_bestF1, target_names=["Non-binding (0)", "Binding (1)"])  # <-- NEW CODE
print(report_bestF1)  # <-- NEW CODE

cm_bestF1 = confusion_matrix(y_test, y_pred_bestF1)  # <-- NEW CODE
plt.figure(figsize=(5,4))
sns.heatmap(cm_bestF1, annot=True, fmt="d", cmap="Blues", cbar=False,
            xticklabels=["Pred 0", "Pred 1"],
            yticklabels=["Actual 0", "Actual 1"])
plt.title(f"Confusion Matrix (Threshold={best_threshold:.3f}, Best F1)")  # <-- NEW CODE
plt.xlabel("Predicted")
plt.ylabel("Actual")
cm_bestF1_path = os.path.join(plots_dir, f"confusion_matrix_thresh_{best_threshold:.3f}.png")  # <-- NEW CODE
plt.savefig(cm_bestF1_path)
print(f"Confusion matrix (best F1) plot saved to: {cm_bestF1_path}")
plt.show()

# --------------------
# 9) Evaluate with threshold for ~70% precision (if found)
# --------------------
if chosen_threshold is not None:
    print(f"\n--- Evaluating at ~70% precision threshold = {chosen_threshold:.3f} ---")  # <-- NEW CODE
    y_pred_70p = (y_pred_probs >= chosen_threshold).astype(int)  # <-- NEW CODE
    report_70p = classification_report(y_test, y_pred_70p, target_names=["Non-binding (0)", "Binding (1)"])  # <-- NEW CODE
    print(report_70p)  # <-- NEW CODE
    
    cm_70p = confusion_matrix(y_test, y_pred_70p)  # <-- NEW CODE
    plt.figure(figsize=(5,4))
    sns.heatmap(cm_70p, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=["Pred 0", "Pred 1"],
                yticklabels=["Actual 0", "Actual 1"])
    plt.title(f"Confusion Matrix (Threshold={chosen_threshold:.3f}, ~70% Precision)")  # <-- NEW CODE
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    cm_70p_path = os.path.join(plots_dir, f"confusion_matrix_thresh_{chosen_threshold:.3f}.png")  # <-- NEW CODE
    plt.savefig(cm_70p_path)
    print(f"Confusion matrix (~70% precision) plot saved to: {cm_70p_path}")
    plt.show()
else:
    print("\nNo threshold found with ~70% precision, skipping that evaluation.")  # <-- NEW CODE
