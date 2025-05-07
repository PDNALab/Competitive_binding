# Directory: working_data/scripts
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

# --------------------
# 1) Load the aggregated data
# --------------------
aggregated_file = os.path.join("..", "working_data", "data", "aggregated_data.csv")
df = pd.read_csv(aggregated_file)
print("Aggregated data loaded. Shape:", df.shape)

# For this analysis, we use the original sequences (assumed to be strings) and binding labels.
sequences = df['sequence']
labels = df['binding']

# --------------------
# 2) Feature Extraction: Extract k-mer features using CountVectorizer
# --------------------
# Choose k value. Here, we choose k = 6 as an example.
k = 6  # You can adjust this value to experiment with different motif lengths

# CountVectorizer with analyzer='char' will extract overlapping k-mers from each sequence.
vectorizer = CountVectorizer(analyzer='char', ngram_range=(k, k))
X_kmers = vectorizer.fit_transform(sequences)
print("Extracted k-mer features with k =", k, " -> Shape:", X_kmers.shape)

# --------------------
# 3) Split the data into training and testing sets (80/20 split, stratified by binding label)
# --------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_kmers, labels, test_size=0.2, stratify=labels, random_state=42
)
print("Train set shape:", X_train.shape, "Test set shape:", X_test.shape)

# --------------------
# 4) Train a Logistic Regression Classifier
# --------------------
# Using class_weight='balanced' to address class imbalance
clf = LogisticRegression(max_iter=1000, class_weight='balanced', solver='liblinear')
clf.fit(X_train, y_train)
print("Logistic Regression model trained.")

# --------------------
# 5) Evaluate the Model
# --------------------
y_pred = clf.predict(X_test)
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Non-binding (0)", "Binding (1)"]))

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
            xticklabels=["Pred 0", "Pred 1"],
            yticklabels=["Actual 0", "Actual 1"])
plt.title("Confusion Matrix - Logistic Regression on k-mer Features")
plt.xlabel("Predicted")
plt.ylabel("Actual")
cm_path = os.path.join("..", "working_data", "plots", "confusion_matrix_kmer.png")
plt.savefig(cm_path)
print("Confusion matrix plot saved to:", cm_path)
plt.show()

# Optionally, compute ROC-AUC score
y_pred_proba = clf.predict_proba(X_test)[:, 1]
roc_auc = roc_auc_score(y_test, y_pred_proba)
print(f"ROC AUC Score: {roc_auc:.3f}")

# --------------------
# 6) Analyze Feature Importances (Coefficients)
# --------------------
# Get the mapping from k-mer to feature index
# Try using get_feature_names_out(), otherwise fallback to get_feature_names()
try:
    feature_names = np.array(vectorizer.get_feature_names_out())  # <-- Preferred method (sklearn >= 1.0)
except AttributeError:
    feature_names = np.array(vectorizer.get_feature_names())      # <-- Fallback for older versions

# Get the coefficients from logistic regression model.
# Positive coefficients indicate higher likelihood for binding, negative for non-binding.
coefficients = clf.coef_[0]

# Sort features by coefficient value
sorted_idx = np.argsort(coefficients)
top_n = 10  # Number of top features to display for each class

print("\nTop k-mer features associated with Non-binding (negative coefficients):")
for feat, coef in zip(feature_names[sorted_idx][:top_n], coefficients[sorted_idx][:top_n]):
    print(f"{feat}: {coef:.3f}")

print("\nTop k-mer features associated with Binding (positive coefficients):")
for feat, coef in zip(feature_names[sorted_idx][-top_n:], coefficients[sorted_idx][-top_n:]):
    print(f"{feat}: {coef:.3f}")

# --------------------
# 7) Plot Top Features
# --------------------
# Prepare data for plotting
top_features = np.concatenate((feature_names[sorted_idx][:top_n], feature_names[sorted_idx][-top_n:]))
top_coefs = np.concatenate((coefficients[sorted_idx][:top_n], coefficients[sorted_idx][-top_n:]))

# Create a DataFrame for easier plotting
df_features = pd.DataFrame({"kmer": top_features, "coefficient": top_coefs})
df_features.sort_values("coefficient", inplace=True)

plt.figure(figsize=(8,5))
sns.barplot(x="coefficient", y="kmer", data=df_features, palette="vlag")
plt.title(f"Top {top_n} k-mer Features for Binding Prediction (k={k})")
plt.xlabel("Coefficient Value")
plt.ylabel("k-mer")
plot_path = os.path.join("..", "working_data", "plots", "top_kmer_features.png")
plt.savefig(plot_path)
print("Top k-mer features plot saved to:", plot_path)
plt.show()
