# Directory: working_data/scripts
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.utils import class_weight
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, Conv1D, GlobalMaxPooling1D, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

# Define the 20 standard amino acids and create a mapping to integers.
# 0 is reserved for unknown tokens.
aa_list = list("ACDEFGHIKLMNPQRSTVWY")
aa_to_int = {aa: idx + 1 for idx, aa in enumerate(aa_list)}

def encode_sequence(seq):
    """
    Encode a protein sequence as a list of integers using the aa_to_int mapping.
    Unknown amino acids are mapped to 0.
    """
    return [aa_to_int.get(aa, 0) for aa in seq]

# Load the aggregated CSV data
aggregated_file = os.path.join("..", "working_data", "data", "aggregated_data.csv")
df = pd.read_csv(aggregated_file)
print("Loaded aggregated data with shape:", df.shape)

# Encode sequences and add as a new column
df['encoded_sequence'] = df['sequence'].apply(encode_sequence)

# Prepare input (X) and target (y)
X = np.array(df['encoded_sequence'].tolist())  # shape: (num_samples, 25)
y = df['binding'].values

# Split the data into training and testing sets (80/20 split), stratified by the binding label
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
print("Training set shape:", X_train.shape)
print("Testing set shape:", X_test.shape)

# Compute class weights to mitigate class imbalance
class_weights = class_weight.compute_class_weight(class_weight='balanced', classes=np.unique(y_train), y=y_train)
class_weights_dict = {i: weight for i, weight in enumerate(class_weights)}
print("Class weights:", class_weights_dict)

# Build a simple 1D CNN model for sequence classification
vocab_size = len(aa_to_int) + 1  # +1 for the padding/unknown token (0)
embedding_dim = 16
input_length = 25

model = Sequential([
    Embedding(input_dim=vocab_size, output_dim=embedding_dim, input_length=input_length),
    Conv1D(filters=64, kernel_size=3, activation='relu'),
    GlobalMaxPooling1D(),
    Dropout(0.5),
    Dense(32, activation='relu'),
    Dense(1, activation='sigmoid')  # Sigmoid for binary classification
])

model.compile(optimizer=Adam(learning_rate=0.001), loss='binary_crossentropy', metrics=['accuracy'])
model.summary()

# Set up callbacks: EarlyStopping and ModelCheckpoint to save the best model based on validation loss
checkpoint_path = os.path.join("..", "working_data", "models", "cnn_model.h5")
callbacks = [
    EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
    ModelCheckpoint(filepath=checkpoint_path, monitor='val_loss', save_best_only=True)
]

# Train the model
history = model.fit(
    X_train, y_train,
    epochs=50,
    batch_size=32,
    validation_split=0.1,
    class_weight=class_weights_dict,
    callbacks=callbacks
)

# Evaluate the model on the test set
loss, accuracy = model.evaluate(X_test, y_test)
print(f"Test Loss: {loss:.4f}, Test Accuracy: {accuracy:.4f}")

# Save the final trained model to the models folder
final_model_path = os.path.join("..", "working_data", "models", "cnn_model_final.h5")
model.save(final_model_path)
print("Model saved to:", final_model_path)
