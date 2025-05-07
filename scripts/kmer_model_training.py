# Directory: working_data/scripts/kmer_model_training.py
import os
import time
import multiprocessing
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, classification_report
import joblib

# --------------------
# Hyperparameters & Config
# --------------------
K = 7  # k-mer length
TEST_SIZE = 0.2
RANDOM_STATE = 42
LR_PARAMS = {
    'solver': 'liblinear',
    'class_weight': 'balanced',
    'max_iter': 1000,
    'C': 1.0
}

# Paths
DATA_FILE = os.path.join('..', 'working_data', 'data', 'aggregated_data.csv')
MODEL_DIR = os.path.join('..', 'working_data', 'models')
MODEL_PATH = os.path.join(MODEL_DIR, 'kmer_logreg_model.pkl')
VEC_PATH = os.path.join(MODEL_DIR, 'kmer_vectorizer.pkl')

# --------------------
# Load and prepare data
# --------------------
df = pd.read_csv(DATA_FILE)
# Binary label: binding if relevance > 0
df['label'] = (df['relevance'] > 0).astype(int)
sequences = df['sequence']
labels = df['label']
print(f"Loaded {len(df)} samples ({labels.sum()} binders, {len(df)-labels.sum()} non-binders)")

# --------------------
# Feature extraction: k-mer counts
# --------------------
vectorizer = CountVectorizer(analyzer='char', ngram_range=(K, K), lowercase=False)
X = vectorizer.fit_transform(sequences)
print(f"Extracted k={K} mer features: shape {X.shape}")

# --------------------
# Train-test split
# --------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, labels, test_size=TEST_SIZE, stratify=labels, random_state=RANDOM_STATE
)
print(f"Train samples: {X_train.shape[0]}, Test samples: {X_test.shape[0]}")

# --------------------
# Training
# --------------------
start = time.time()
clf = LogisticRegression(**LR_PARAMS)
print("Training Logistic Regression with params:", LR_PARAMS)
clf.fit(X_train, y_train)
elapsed = time.time() - start
print(f"Training completed in {elapsed:.2f} seconds using {multiprocessing.cpu_count()} CPUs")

# --------------------
# Evaluation on Test Set
# --------------------
y_pred_proba = clf.predict_proba(X_test)[:, 1]
roc_auc = roc_auc_score(y_test, y_pred_proba)
print(f"Test ROC AUC: {roc_auc:.3f}")
y_pred = (y_pred_proba >= 0.5).astype(int)
print("Classification Report (threshold=0.5):")
print(classification_report(y_test, y_pred, target_names=['Non-binding', 'Binding']))

# --------------------
# Save Model & Vectorizer
# --------------------
os.makedirs(MODEL_DIR, exist_ok=True)
joblib.dump(clf, MODEL_PATH)
joblib.dump(vectorizer, VEC_PATH)
print(f"Model saved to: {MODEL_PATH}")
print(f"Vectorizer saved to: {VEC_PATH}")
