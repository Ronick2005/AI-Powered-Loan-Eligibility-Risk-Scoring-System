from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import ValidationError
from api.models import Borrower
from api.utils import predict_risk, get_model_performance
import uvicorn
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI()

@app.exception_handler(ValidationError)
async def validation_exception_handler(request: Request, exc: ValidationError):
    # Handles Pydantic validation errors, returning a 422 Unprocessable Entity response.
    
    return JSONResponse(
        status_code=422,
        content={"detail": exc.errors(), "body": exc.body},
    )

@app.post("/predict")
def predict(borrower: Borrower):
    # Predicts the risk score for a borrower based on their features.

    try:
        risk_score = predict_risk(borrower)
        # Defining risk levels based on score thresholds
        if risk_score < 0.33:
            risk_level = "Low"
        elif risk_score < 0.66:
            risk_level = "Medium"
        else:
            risk_level = "High"
        return {"risk_score": risk_score, "risk_level": risk_level}
    
    except FileNotFoundError as e:
        logger.error(f"Model file not found: {e}")
        raise HTTPException(status_code=500, detail="Model files are missing. Please ensure the model is trained and available.")
    
    except Exception as e:
        logger.error(f"An error occurred during prediction: {e}")
        raise HTTPException(status_code=500, detail="An unexpected error occurred during prediction.")

@app.get("/performance")
def performance():
    # Returns the model performance summary and feature importance.

    try:
        performance_summary = get_model_performance()
        return performance_summary
    
    except FileNotFoundError as e:
        logger.error(f"Model metadata file not found: {e}")
        raise HTTPException(status_code=500, detail="Model metadata not found. Please ensure the model is trained and metadata is available.")
    
    except Exception as e:
        logger.error(f"An error occurred while fetching performance data: {e}")
        raise HTTPException(status_code=500, detail="An unexpected error occurred while fetching performance data.")

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
