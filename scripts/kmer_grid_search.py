# Directory: working_data/scripts/kmer_grid_search.py
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

# --------------------
# Load aggregated data (with multiple binding tests)
# --------------------
aggregated_file = os.path.join("..", "working_data", "data", "aggregated_data.csv")
df = pd.read_csv(aggregated_file)
sequences = df['sequence']
# Define binary labels: binding if any test flag is 1 (relevance > 0)
labels = (df['relevance'] > 0).astype(int)
print(f"Data loaded. Total samples: {len(df)}; Binding samples: {labels.sum()}\n")

# --------------------
# Define range of k values to test (3 through 10)
# --------------------
k_values = list(range(3, 11))  # k = 3,4,...,10
results = []

for k in k_values:
    print(f"=== Testing k = {k} ===")
    # Build k-mer features
    vectorizer = CountVectorizer(analyzer='char', ngram_range=(k, k), lowercase=False)
    X_kmers = vectorizer.fit_transform(sequences)
    print(f"k={k} -> Feature matrix shape: {X_kmers.shape}")

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_kmers, labels, test_size=0.2, stratify=labels, random_state=42
    )
    
    # Logistic regression with balanced weights
    clf = LogisticRegression(max_iter=1000, class_weight='balanced', solver='liblinear')
    clf.fit(X_train, y_train)

    # Evaluate ROC AUC
    y_pred_proba = clf.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_pred_proba)
    print(f"ROC AUC for k={k}: {auc:.3f}\n")
    results.append((k, auc))

# --------------------
# Summarize results
# --------------------
print("=== Summary of k vs. ROC AUC ===")
for k, auc in results:
    print(f"k={k}, ROC AUC={auc:.3f}")

# --------------------
# Plot AUC vs. k
# --------------------
ks, aucs = zip(*results)
plt.figure(figsize=(6,4))
plt.plot(ks, aucs, marker='o')
plt.xlabel("k-mer length (k)")
plt.ylabel("ROC AUC")
plt.title("ROC AUC vs. k-mer length (k)")
plt.xticks(ks)
plt.grid(True)

plots_dir = os.path.join("..", "working_data", "plots")
os.makedirs(plots_dir, exist_ok=True)
plot_path = os.path.join(plots_dir, "k_vs_auc.png")
plt.savefig(plot_path)
print(f"AUC vs. k plot saved to: {plot_path}")
plt.show()
