# Directory: working_data/scripts
import os
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

def main():
    # --------------------
    # 1) Load Data
    # --------------------
    aggregated_file = os.path.join("..", "working_data", "data", "aggregated_data.csv")
    df = pd.read_csv(aggregated_file)
    sequences = df['sequence']
    labels = df['binding']
    print("Data loaded. Shape:", df.shape)

    # --------------------
    # 2) Create k-mer Features (with lowercase disabled)
    # --------------------
    k = 5  # using k=5 as per your latest run
    # <-- UPDATED: Set lowercase=False so that k-mers remain uppercase.
    vectorizer = CountVectorizer(analyzer='char', ngram_range=(k, k), lowercase=False)
    X_kmers = vectorizer.fit_transform(sequences)
    print(f"Created k={k} mer features. Shape: {X_kmers.shape}")

    # --------------------
    # 3) Train Logistic Regression
    # --------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X_kmers, labels, test_size=0.2, stratify=labels, random_state=42
    )
    clf = LogisticRegression(max_iter=1000, class_weight='balanced', solver='liblinear')
    clf.fit(X_train, y_train)
    print("Logistic Regression trained on k-mer features.")
    print(f"Test ROC AUC Score: {roc_auc_score(y_test, clf.predict_proba(X_test)[:,1]):.3f}")

    # --------------------
    # 4) Identify Top K-mers for Binding vs. Non-binding
    # --------------------
    try:
        feature_names = np.array(vectorizer.get_feature_names_out())
    except AttributeError:
        feature_names = np.array(vectorizer.get_feature_names())
    
    coefs = clf.coef_[0]
    sorted_idx = np.argsort(coefs)
    top_n = 10
    
    top_nonbind_kmers = feature_names[sorted_idx][:top_n]
    top_bind_kmers = feature_names[sorted_idx][-top_n:]

    print("\nTop 10 Non-binding k-mers:", top_nonbind_kmers)
    print("Top 10 Binding k-mers:", top_bind_kmers)

    # --------------------
    # 5) Frequency Analysis of Top K-mers
    # --------------------
    # Function to count how many sequences in a subset contain each k-mer.
    def count_sequences_with_kmer(kmer_list, seq_subset):
        counts = {}
        for kmer in kmer_list:
            # Convert sequence to uppercase to match kmer tokens
            c = sum(kmer in seq.upper() for seq in seq_subset)
            counts[kmer] = c
        return counts
    
    # Split the data into binding vs non-binding subsets
    bind_subset = df[df['binding'] == 1]['sequence']
    nonbind_subset = df[df['binding'] == 0]['sequence']

    bind_counts_for_nonbind_kmers = count_sequences_with_kmer(top_nonbind_kmers, bind_subset)
    nonbind_counts_for_nonbind_kmers = count_sequences_with_kmer(top_nonbind_kmers, nonbind_subset)

    bind_counts_for_bind_kmers = count_sequences_with_kmer(top_bind_kmers, bind_subset)
    nonbind_counts_for_bind_kmers = count_sequences_with_kmer(top_bind_kmers, nonbind_subset)

    # --------------------
    # 6) Print Frequency Tables
    # --------------------
    print("\n=== Frequency Analysis for Top 10 Non-binding k-mers ===")
    print("k-mer\t#in Non-bind\t#in Bind\tTotal Non-bind\tTotal Bind")
    total_nonbind = len(nonbind_subset)
    total_bind = len(bind_subset)
    for kmer in top_nonbind_kmers:
        print(f"{kmer}\t{nonbind_counts_for_nonbind_kmers[kmer]}\t\t{bind_counts_for_nonbind_kmers[kmer]}\t\t{total_nonbind}\t\t{total_bind}")

    print("\n=== Frequency Analysis for Top 10 Binding k-mers ===")
    print("k-mer\t#in Non-bind\t#in Bind\tTotal Non-bind\tTotal Bind")
    for kmer in top_bind_kmers:
        print(f"{kmer}\t{nonbind_counts_for_bind_kmers[kmer]}\t\t{bind_counts_for_bind_kmers[kmer]}\t\t{total_nonbind}\t\t{total_bind}")

if __name__ == "__main__":
    main()
