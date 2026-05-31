from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field
from typing import Literal
import pandas as pd
import joblib
import os

app = FastAPI(
    title="Loan Eligibility REST API",
    description="A machine learning REST API to predict housing loan approval status.",
    version="1.0.0"
)

# Setup templates
templates = Jinja2Templates(directory="templates")

# Global variables for models
model_rf = None
model_dt = None

@app.on_event("startup")
def load_models():
    global model_rf, model_dt
    print("--- Loading models ---")
    try:
        model_rf = joblib.load("model_rf.joblib")
        print("Loaded Random Forest model successfully.")
    except Exception as e:
        print(f"Error loading model_rf.joblib: {e}")
        
    try:
        model_dt = joblib.load("model_dt.joblib")
        print("Loaded Decision Tree model successfully.")
    except Exception as e:
        print(f"Error loading model_dt.joblib: {e}")

# Request Model
class LoanApplication(BaseModel):
    no_of_dependents: int = Field(..., ge=0, le=15, description="Number of dependents of the applicant", example=2)
    education: Literal["Graduate", "Not Graduate"] = Field(..., description="Education level of the applicant", example="Graduate")
    self_employed: Literal["Yes", "No"] = Field(..., description="Is the applicant self-employed?", example="No")
    income_annum: float = Field(..., ge=0, description="Annual income of the applicant", example=9600000)
    loan_amount: float = Field(..., ge=0, description="Loan amount requested", example=29900000)
    loan_term: int = Field(..., ge=1, le=50, description="Tenure of the loan in years", example=12)
    cibil_score: int = Field(..., ge=300, le=900, description="CIBIL score of the applicant (300-900)", example=778)
    residential_assets_value: float = Field(..., ge=0, description="Value of residential assets", example=20000000)
    commercial_assets_value: float = Field(..., ge=0, description="Value of commercial assets", example=0)
    luxury_assets_value: float = Field(..., ge=0, description="Value of luxury assets", example=29200000)
    bank_asset_value: float = Field(..., ge=0, description="Value of bank assets", example=1500000)
    model_type: Literal["rf", "dt"] = Field("rf", description="Model type: 'rf' for Random Forest, 'dt' for Decision Tree", example="rf")

# Response Model
class LoanPredictionResponse(BaseModel):
    loan_status: str = Field(..., description="Approval status (Approved or Rejected)")
    status_code: int = Field(..., description="1 for Approved, 0 for Rejected")
    approval_probability: float = Field(..., description="Probability of approval (0.0 to 1.0)")
    cibil_rating: str = Field(..., description="CIBIL Score tier categorization")
    model_used: str = Field(..., description="Name of the model used for inference")

def get_cibil_rating(score: int) -> str:
    if score >= 800:
        return "Excellent"
    elif score >= 740:
        return "Very Good"
    elif score >= 670:
        return "Good"
    elif score >= 580:
        return "Fair"
    else:
        return "Poor"

@app.post("/predict", response_model=LoanPredictionResponse)
def predict_eligibility(payload: LoanApplication):
    # Determine model to use
    if payload.model_type == "rf":
        model = model_rf
        model_name = "Random Forest Classifier"
    else:
        model = model_dt
        model_name = "Decision Tree Classifier"
        
    if model is None:
        raise HTTPException(status_code=503, detail=f"Model '{model_name}' is not loaded or unavailable.")
        
    try:
        # Map categorical variables as trained
        education_val = 1 if payload.education == "Graduate" else 0
        self_employed_val = 1 if payload.self_employed == "Yes" else 0
        
        # Engineer asset features
        movable_assets_val = payload.bank_asset_value + payload.luxury_assets_value
        immovable_assets_val = payload.residential_assets_value + payload.commercial_assets_value
        
        # Create input dataframe in the exact order expected by preprocessor:
        # Scaled: 'no_of_dependents', 'income_annum', 'loan_amount', 'loan_term', 'cibil_score', 'Movable_assets', 'Immovable_assets'
        # Remainder (passthrough): 'education', 'self_employed'
        # Note: Scikit-learn ColumnTransformer references columns by name if passed as DataFrame.
        input_data = pd.DataFrame([{
            'no_of_dependents': payload.no_of_dependents,
            'education': education_val,
            'self_employed': self_employed_val,
            'income_annum': payload.income_annum,
            'loan_amount': payload.loan_amount,
            'loan_term': payload.loan_term,
            'cibil_score': payload.cibil_score,
            'Movable_assets': movable_assets_val,
            'Immovable_assets': immovable_assets_val
        }])
        
        # Run prediction
        prediction = model.predict(input_data)[0]
        probabilities = model.predict_proba(input_data)[0]
        approval_prob = float(probabilities[1]) # Probability of class 1 (Approved)
        
        status_text = "Approved" if prediction == 1 else "Rejected"
        
        return LoanPredictionResponse(
            loan_status=status_text,
            status_code=int(prediction),
            approval_probability=round(approval_prob, 4),
            cibil_rating=get_cibil_rating(payload.cibil_score),
            model_used=model_name
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "models_loaded": {
            "random_forest": model_rf is not None,
            "decision_tree": model_dt is not None
        }
    }

@app.get("/", response_class=HTMLResponse)
def index_page(request: Request):
    return templates.TemplateResponse(request=request, name="index.html", context={})
