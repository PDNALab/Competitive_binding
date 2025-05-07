# Directory: working_data/scripts/kmer_model_inference.py
import os
import joblib

def predict_sequence(seq, model, vectorizer):
    """
    Given a protein sequence string, returns the predicted binding probability and class.
    """
    # Transform the sequence using the vectorizer (expects a list of sequences)
    X = vectorizer.transform([seq])
    # prob = model.predict_proba(X)[0,1]
    # pred = model.predict(X)[0]
    prob = model.predict_proba(X)[0,1]
    custom_threshold = 0.748
    pred = 1 if prob >= custom_threshold else 0

    return prob, pred

def main():
    # Load the saved model and vectorizer
    model_path = os.path.join("..", "working_data", "models", "kmer_logreg_model.pkl")
    vec_path = os.path.join("..", "working_data", "models", "kmer_vectorizer.pkl")
    
    model = joblib.load(model_path)
    vectorizer = joblib.load(vec_path)
    
    print(f"Model loaded from: {model_path}")
    print(f"Vectorizer loaded from: {vec_path}")
    
    # Example sequences (replace or add your own test sequences)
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
            print(f"Sequence '{seq}' is length {len(seq)}; expected 25. Skipping.")
            continue
        
        prob, pred = predict_sequence(seq, model, vectorizer)
        class_label = "BINDING" if pred == 1 else "NON-BINDING"
        print(f"Sequence: {seq}")
        print(f"Predicted binding probability: {prob:.3f}")
        print(f"Predicted class: {class_label}")
        print("-" * 40)

if __name__ == "__main__":
    main()
