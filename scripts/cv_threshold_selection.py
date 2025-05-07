# Directory: working_data/scripts/cv_threshold_selection.py
import os
import time
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve, classification_report

# --------------------
# Record start time
# --------------------
start_time = time.time()

# --------------------
# Configuration
# --------------------
DESIRED_PRECISION = 0.70  # target precision for threshold tuning
K_FOLDS = 5
TEST_SIZE = 0.2
RANDOM_STATE = 42
LR_PARAMS = {
    'solver': 'liblinear',
    'class_weight': 'balanced',
    'max_iter': 1000,
    'C': 1.0
}

# Paths
DATA_FILE = os.path.join("..", "working_data", "data", "aggregated_data.csv")
VEC_FILE = os.path.join("..", "working_data", "models", "kmer_vectorizer.pkl")
MODEL_DIR = os.path.join("..", "working_data", "models")

# --------------------
# Load data
# --------------------
df = pd.read_csv(DATA_FILE)
# Binary label: binding if relevance > 0
df['label'] = (df['relevance'] > 0).astype(int)
sequences = df['sequence']
labels = df['label'].values
print(f"Loaded {len(df)} samples ({labels.sum()} binders, {len(labels)-labels.sum()} non-binders)")

# --------------------
# Load vectorizer and transform
# --------------------
vectorizer = joblib.load(VEC_FILE)
X_all = vectorizer.transform(sequences)
print(f"Feature matrix shape: {X_all.shape}")

# --------------------
# Split into train+val and test
# --------------------
X_trainval, X_test, y_trainval, y_test = train_test_split(
    X_all, labels, test_size=TEST_SIZE, stratify=labels, random_state=RANDOM_STATE
)
print(f"Train+Val: {X_trainval.shape[0]} samples, Test: {X_test.shape[0]} samples")

# --------------------
# Cross-validation for threshold selection
# --------------------
skf = StratifiedKFold(n_splits=K_FOLDS, shuffle=True, random_state=RANDOM_STATE)
thresholds = []
fold = 1
for train_idx, val_idx in skf.split(X_trainval, y_trainval):
    X_tr, X_val = X_trainval[train_idx], X_trainval[val_idx]
    y_tr, y_val = y_trainval[train_idx], y_trainval[val_idx]

    clf = LogisticRegression(**LR_PARAMS)
    clf.fit(X_tr, y_tr)
    y_val_proba = clf.predict_proba(X_val)[:, 1]

    precisions, recalls, thr = precision_recall_curve(y_val, y_val_proba)
    idx = np.where(precisions >= DESIRED_PRECISION)[0]
    if len(idx) == 0:
        print(f"[Fold {fold}] No threshold achieves {DESIRED_PRECISION*100:.0f}% precision")
    else:
        # offset index by -1 to map to threshold array
        chosen = idx[0] - 1
        threshold_selected = thr[0] if chosen < 0 else thr[chosen]
        print(f"[Fold {fold}] Threshold for {DESIRED_PRECISION*100:.0f}% precision: {threshold_selected:.3f}")
        thresholds.append(threshold_selected)
    fold += 1

# --------------------
# Summary of thresholds
# --------------------
valid_thresh = [t for t in thresholds if t is not None]
if not valid_thresh:
    print(f"No valid thresholds found for {DESIRED_PRECISION*100:.0f}% precision.")
else:
    mean_thr = np.mean(valid_thresh)
    std_thr = np.std(valid_thresh)
    print(f"\nCross-validated thresholds: {valid_thresh}")
    print(f"Mean threshold = {mean_thr:.3f}, Std = {std_thr:.3f}")

    # --------------------
    # Retrain on full train+val and evaluate on hold-out test
    # --------------------
    final_clf = LogisticRegression(**LR_PARAMS)
    final_clf.fit(X_trainval, y_trainval)
    y_test_proba = final_clf.predict_proba(X_test)[:, 1]
    y_test_pred = (y_test_proba >= mean_thr).astype(int)
    print(f"\nFinal evaluation on test at threshold={mean_thr:.3f}")
    print(classification_report(y_test, y_test_pred, target_names=["Non-binding", "Binding"]))

# --------------------
# Total runtime
# --------------------
elapsed = time.time() - start_time
print(f"\nCross-validation threshold selection completed in {elapsed:.2f} seconds.")
