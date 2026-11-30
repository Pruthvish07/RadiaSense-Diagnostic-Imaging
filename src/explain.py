import shap
import matplotlib.pyplot as plt

def generate_shap_values(model, X_sample):
    """
    Computes SHAP values for tree-based models (XGBoost / Random Forest).
    """
    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X_sample)
    return explainer, shap_values