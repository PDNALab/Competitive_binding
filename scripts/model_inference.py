# Directory: working_data/scripts
import os
import numpy as np
import tensorflow as tf

# NEW: Change the threshold to 0.3 for testing
TEST_THRESHOLD = 0.3  # <-- New threshold value for inference

# Define the 20 standard amino acids and mapping
aa_list = list("ACDEFGHIKLMNPQRSTVWY")
aa_to_int = {aa: idx + 1 for idx, aa in enumerate(aa_list)}

def encode_sequence(seq):
    """
    Encode a protein sequence as a list of integers using the aa_to_int mapping.
    Unknown amino acids map to 0.
    """
    return [aa_to_int.get(aa, 0) for aa in seq]

def predict_binding(sequence, model, threshold=TEST_THRESHOLD):
    """
    Given a single protein sequence (string) and a trained model,
    returns the predicted probability and predicted class (0 or 1)
    using the specified threshold.
    """
    # Encode the sequence
    encoded = encode_sequence(sequence)
    
    # Model expects a 2D array: [batch_size, sequence_length]
    x_input = np.array([encoded])
    
    # Get predicted probability
    prob = model.predict(x_input)[0][0]
    
    # Classify based on threshold
    prediction = 1 if prob >= threshold else 0
    
    return prob, prediction

if __name__ == "__main__":
    # Load the final trained model
    model_path = os.path.join("..", "working_data", "models", "cnn_model_final.h5")
    model = tf.keras.models.load_model(model_path)
    print(f"Model loaded from: {model_path}")
    print(f"Using threshold = {TEST_THRESHOLD}")

    # EXAMPLE USAGE:
    # Test sequences (replace or add your sequences here)
    test_sequences = [
        "FLEDPSVLTKDKLKSELVANNVTLP",  # Expected to be binding
        "LEDPSVLTKDKLKSELVANNVTLPA",  # Expected to be binding
        "EDPSVLTKDKLKSELVANNVTLPAG",  # Expected to be binding
        "DPSVLTKDKLKSELVANNVTLPAGE",  # Expected to be binding
        "MPEFLEDPSVLTKDKLKSELVANNV",  # Expected to be non-binding
        "PEFLEDPSVLTKDKLKSELVANNVT",  # Expected to be non-binding
        "EFLEDPSVLTKDKLKSELVANNVTL",  # Expected to be non-binding
    ]
    
    for seq in test_sequences:
        if len(seq) != 25:
            print(f"Sequence '{seq}' is length {len(seq)}, expected 25. Skipping.")
            continue
        
        prob, pred = predict_binding(seq, model, threshold=TEST_THRESHOLD)
        class_label = "BINDING" if pred == 1 else "NON-BINDING"
        print(f"Sequence: {seq}")
        print(f"Predicted probability of binding: {prob:.3f}")
        print(f"Predicted class (threshold={TEST_THRESHOLD}): {class_label}")
        print("-"*40)
