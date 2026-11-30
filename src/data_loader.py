import pandas as pd
import os

def load_dataset(filepath: str) -> pd.DataFrame:
    """
    Loads a CSV dataset safely and verifies its existence.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset not found at: {filepath}")
    
    df = pd.read_csv(filepath)
    print(f"Loaded dataset with shape: {df.shape}")
    return df