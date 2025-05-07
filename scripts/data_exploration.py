# Directory: working_data/scripts/data_exploration.py
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# --------------------
# 1) Load aggregated data
# --------------------
aggregated_file = os.path.join("..", "working_data", "data", "aggregated_data.csv")
df = pd.read_csv(aggregated_file)
print(f"Aggregated data loaded. Shape: {df.shape}")

# Compute binary binding label and sequence length
# Binding if relevance > 0
df['binding_label'] = df['relevance'] > 0
df['binding_label'] = df['binding_label'].map({False: 'Non-binding', True: 'Binding'})
df['seq_length'] = df['sequence'].str.len()

# Create plots directory
plots_dir = os.path.join("..", "working_data", "plots")
os.makedirs(plots_dir, exist_ok=True)

# --------------------
# 2) Bar chart: Binding vs Non-binding counts
# --------------------
binding_counts = df['binding_label'].value_counts()
plt.figure(figsize=(6,4))
sns.barplot(x=binding_counts.index, y=binding_counts.values, palette='pastel')
plt.title('Count of Binding vs Non-binding Sequences')
plt.ylabel('Count')
plt.xlabel('Class')
binding_plot = os.path.join(plots_dir, 'binding_distribution.png')
plt.savefig(binding_plot)
print(f"Binding distribution plot saved to: {binding_plot}")
plt.show()

# --------------------
# 3) Bar chart: Relevance distribution
# --------------------
relevance_counts = df['relevance'].value_counts().sort_index()
plt.figure(figsize=(8,4))
sns.barplot(x=relevance_counts.index.astype(str), y=relevance_counts.values, palette='viridis')
plt.title('Distribution of Sequence Relevance (Number of Binding Tests Positive)')
plt.ylabel('Count')
plt.xlabel('Relevance (sum of binding tests)')
rel_plot = os.path.join(plots_dir, 'relevance_distribution.png')
plt.savefig(rel_plot)
print(f"Relevance distribution plot saved to: {rel_plot}")
plt.show()

# --------------------
# 4) Histogram: Sequence length distribution
# --------------------
plt.figure(figsize=(6,4))
sns.histplot(df['seq_length'], bins=range(df['seq_length'].min(), df['seq_length'].max()+2), kde=False)
plt.title('Sequence Length Distribution')
plt.xlabel('Sequence Length (amino acids)')
plt.ylabel('Count')
length_plot = os.path.join(plots_dir, 'sequence_length_histogram.png')
plt.savefig(length_plot)
print(f"Sequence length histogram saved to: {length_plot}")
plt.show()
