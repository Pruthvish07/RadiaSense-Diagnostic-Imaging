import joblib
import os

def save_model(model, filepath: str = "models/model.pkl") -> None:
    """Saves a trained model to disk."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    joblib.dump(model, filepath)
    print(f"Model saved successfully to {filepath}")

def load_model(filepath: str = "models/model.pkl"):
    """Loads a trained model from disk."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"No saved model found at {filepath}")
    return joblib.load(filepath)