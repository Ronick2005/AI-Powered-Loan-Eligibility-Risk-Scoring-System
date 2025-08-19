import joblib
import json
import pandas as pd
import os

project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
model_dir = os.path.join(project_dir, "model")

def predict_risk(borrower):
    # Predicts the risk score for a borrower.

    # Load the scaler and model using absolute paths
    scaler_path = os.path.join(model_dir, "scaler.joblib")
    model_path = os.path.join(model_dir, "loan_default_model.joblib")
    metadata_path = os.path.join(model_dir, "model_metadata.json")

    scaler = joblib.load(scaler_path)
    model = joblib.load(model_path)
    
    with open(metadata_path, "r") as f:
        metadata = json.load(f)
    
    # Create a dataframe from the borrower data
    df = pd.DataFrame([borrower.dict()])
    
    # Ensure the columns are in the same order as during training
    df = df[metadata['feature_names']]

    # Scale the data
    scaled_df = scaler.transform(df)

    # Predict the risk score
    prediction = model.predict_proba(scaled_df)[:, 1]
    return float(prediction[0])

def get_model_performance():
    # Returns the model performance summary and feature importance.

    metadata_path = os.path.join(model_dir, "model_metadata.json")
    model_path = os.path.join(model_dir, "loan_default_model.joblib")

    with open(metadata_path, "r") as f:
        metadata = json.load(f)
    
    # Load the best model to get feature importances
    model = joblib.load(model_path)
    
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
    else:
        importances = model.coef_[0]

    feature_importance = pd.DataFrame({
        'Feature': metadata['feature_names'],
        'Importance': importances
    }).sort_values('Importance', ascending=False, key=abs).reset_index(drop=True)
    
    response = {
        "best_model_selected": metadata.get("best_model", "Not available"),
        "model_performance_summary": metadata["model_performances"],
        "feature_importance": feature_importance.to_dict('records')
    }
    
    return response
