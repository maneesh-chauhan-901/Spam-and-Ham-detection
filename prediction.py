"""
SMS Spam Detection System - Prediction Module
This module loads the trained model and vectorizer, and provides the message prediction function.
"""

import os
import numpy as np
import joblib

# Import preprocessing function
from preprocessing import preprocess_text

# Paths for models
MODELS_DIR = "models"
MODEL_PATH = os.path.join(MODELS_DIR, "spam_model.pkl")
VECTORIZER_PATH = os.path.join(MODELS_DIR, "tfidf_vectorizer.pkl")

# Lazy loading of model and vectorizer
_model = None
_vectorizer = None

def load_prediction_resources():
    """Loads the model and vectorizer from disk. Caches in memory."""
    global _model, _vectorizer
    if _model is not None and _vectorizer is not None:
        return _model, _vectorizer
        
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Trained model not found at '{MODEL_PATH}'. "
            f"Please run 'python train_model.py' first to train and save the model."
        )
    if not os.path.exists(VECTORIZER_PATH):
        raise FileNotFoundError(
            f"Vectorizer not found at '{VECTORIZER_PATH}'. "
            f"Please run 'python train_model.py' first."
        )
        
    try:
        _model = joblib.load(MODEL_PATH)
        _vectorizer = joblib.load(VECTORIZER_PATH)
    except Exception as e:
        raise RuntimeError(f"Error loading model resources: {e}")
        
    return _model, _vectorizer

def predict_message(message):
    """
    Predicts whether an SMS message is Spam or Ham.
    
    Args:
        message (str): The raw SMS message to classify.
        
    Returns:
        dict: A dictionary containing:
            - "prediction": "Spam" or "Ham"
            - "confidence": confidence score (float, 0-100)
    """
    # 1. Check whether the message is empty or whitespace
    if not isinstance(message, str) or not message.strip():
        return {
            "prediction": "Invalid",
            "confidence": 0.0,
            "error": "Empty message. Please enter text to analyze."
        }
        
    try:
        # Load resources
        model, vectorizer = load_prediction_resources()
    except Exception as e:
        return {
            "prediction": "Error",
            "confidence": 0.0,
            "error": str(e)
        }
        
    try:
        # 2. Preprocess the message
        cleaned_text = preprocess_text(message)
        
        # If the preprocessed text is empty, the message only had stopwords/punctuation.
        # We'll still predict, but it's highly likely to be Ham.
        if not cleaned_text.strip():
            cleaned_text = ""
            
        # 3. Transform using the saved vectorizer
        X_vect = vectorizer.transform([cleaned_text])
        
        # 4. Predict class (0: Ham, 1: Spam)
        pred_class = model.predict(X_vect)[0]
        prediction_label = "Spam" if pred_class == 1 else "Ham"
        
        # 5. Predict confidence score
        confidence = 100.0
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(X_vect)[0]
            confidence = probs[pred_class] * 100
        elif hasattr(model, "decision_function"):
            decision_score = model.decision_function(X_vect)[0]
            # Convert decision function score to probability using sigmoid function
            prob_class_1 = 1 / (1 + np.exp(-decision_score))
            prob = prob_class_1 if pred_class == 1 else (1 - prob_class_1)
            confidence = prob * 100
            
        return {
            "prediction": prediction_label,
            "confidence": round(float(confidence), 2)
        }
        
    except Exception as e:
        return {
            "prediction": "Error",
            "confidence": 0.0,
            "error": f"Prediction failed: {e}"
        }

if __name__ == "__main__":
    # Test Prediction
    print("Testing prediction on sample messages...")
    
    ham_sample = "Hey are we still meeting for lunch today? Let me know."
    spam_sample = "WINNER! You have won a 1-week holiday to Hawaii! Claim your ticket by calling 08000 123 456 now!"
    
    # Check if files exist before running test
    if os.path.exists(MODEL_PATH) and os.path.exists(VECTORIZER_PATH):
        print("Ham test:", predict_message(ham_sample))
        print("Spam test:", predict_message(spam_sample))
    else:
        print("Models not trained yet. Run 'train_model.py' to run this test.")
