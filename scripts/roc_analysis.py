# Directory: working_data/scripts/roc_analysis.py
import os
import time
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_curve, auc, classification_report, confusion_matrix

# --------------------
# Record start time
# --------------------
start_time = time.time()

def main():
    # --------------------
    # 1) Load aggregated data
    # --------------------
    data_file = os.path.join("..", "working_data", "data", "aggregated_data.csv")
    df = pd.read_csv(data_file)
    sequences = df['sequence']
    # Binary labels: binding if relevance > 0
    labels = (df['relevance'] > 0).astype(int)
    print(f"Data loaded: {len(df)} samples ({labels.sum()} binders, {len(df)-labels.sum()} non-binders)")

    # --------------------
    # 2) Load saved model and vectorizer
    # --------------------
    model_path = os.path.join("..", "working_data", "models", "kmer_logreg_model.pkl")
    vec_path = os.path.join("..", "working_data", "models", "kmer_vectorizer.pkl")
    model = joblib.load(model_path)
    vectorizer = joblib.load(vec_path)
    print(f"Model loaded from: {model_path}")
    print(f"Vectorizer loaded from: {vec_path}\n")

    # --------------------
    # 3) Create k-mer features and split
    # --------------------
    X = vectorizer.transform(sequences)
    X_train, X_test, y_train, y_test = train_test_split(
        X, labels, test_size=0.2, stratify=labels, random_state=42
    )
    print(f"Train set: {X_train.shape[0]} samples, Test set: {X_test.shape[0]} samples")

    # --------------------
    # 4) Predict probabilities
    # --------------------
    y_probs_train = model.predict_proba(X_train)[:, 1]
    y_probs_test = model.predict_proba(X_test)[:, 1]

    # --------------------
    # 5) Compute ROC curves and AUCs
    # --------------------
    fpr_train, tpr_train, _ = roc_curve(y_train, y_probs_train)
    auc_train = auc(fpr_train, tpr_train)
    fpr_test, tpr_test, thresholds_test = roc_curve(y_test, y_probs_test)
    auc_test = auc(fpr_test, tpr_test)
    print(f"Train ROC AUC: {auc_train:.3f}")
    print(f"Test  ROC AUC: {auc_test:.3f}\n")

    # --------------------
    # 6) Plot and save combined ROC curves
    # --------------------
    plt.figure(figsize=(6,4))
    plt.plot(fpr_train, tpr_train, label=f"Train ROC (AUC = {auc_train:.3f})")
    plt.plot(fpr_test, tpr_test, label=f"Test ROC  (AUC = {auc_test:.3f})")
    plt.plot([0, 1], [0, 1], 'r--', label="Random guess")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves: Train vs. Test")
    plt.legend(loc="lower right")
    plots_dir = os.path.join("..", "working_data", "plots")
    os.makedirs(plots_dir, exist_ok=True)
    roc_path = os.path.join(plots_dir, "roc_train_test_comparison.png")
    plt.savefig(roc_path)
    print(f"ROC comparison plot saved to: {roc_path}\n")
    plt.show()

    # --------------------
    # 7) Compute and print Youden's J threshold for test
    # --------------------
    youden_idx = (tpr_test - fpr_test).argmax()
    optimal_thresh = thresholds_test[youden_idx]
    print(f"Optimal threshold (Youden's J on test): {optimal_thresh:.3f}")
    print(f"At this threshold: TPR = {tpr_test[youden_idx]:.3f}, FPR = {fpr_test[youden_idx]:.3f}\n")

    # --------------------
    # 8) Evaluate at optimal threshold on test
    # --------------------
    y_pred_test = (y_probs_test >= optimal_thresh).astype(int)
    print("Classification report on Test at optimal threshold:")
    print(classification_report(y_test, y_pred_test, target_names=["Non-binding", "Binding"]))
    cm_test = confusion_matrix(y_test, y_pred_test)
    print("Test confusion matrix:\n", cm_test)

    # --------------------
    # Total runtime
    # --------------------
    elapsed = time.time() - start_time
    print(f"\nROC analysis completed in {elapsed:.2f} seconds.")

if __name__ == '__main__':
    main()
