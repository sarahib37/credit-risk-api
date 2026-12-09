
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd

from preprocessing import preprocess_applicant

app = FastAPI(
    title="Credit Risk Assessment API",
    description="Experimental ML-based credit risk assessment portfolio prototype",
    version="1.0.0"
)

from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        # "https://YOUR-FRONTEND-DOMAIN.vercel.app",
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = joblib.load("models/credit_risk_model.pkl")
feature_names = joblib.load("models/feature_names.pkl")


class ApplicantData(BaseModel):
    CNT_CHILDREN: int = 0
    AMT_INCOME_TOTAL: float
    AMT_CREDIT: float
    AMT_ANNUITY: float
    AMT_GOODS_PRICE: float
    REGION_POPULATION_RELATIVE: float | None = None
    DAYS_BIRTH: int
    DAYS_EMPLOYED: int | None = None
    DAYS_REGISTRATION: float | None = None
    FLAG_PHONE: int = 0
    FLAG_EMAIL: int = 0
    AMT_REQ_CREDIT_BUREAU_HOUR: float | None = None
    AMT_REQ_CREDIT_BUREAU_DAY: float | None = None
    AMT_REQ_CREDIT_BUREAU_WEEK: float | None = None
    AMT_REQ_CREDIT_BUREAU_MON: float | None = None
    AMT_REQ_CREDIT_BUREAU_QRT: float | None = None
    AMT_REQ_CREDIT_BUREAU_YEAR: float | None = None
    EXT_SOURCE_1: float | None = None
    EXT_SOURCE_2: float | None = None
    EXT_SOURCE_3: float | None = None

    NAME_CONTRACT_TYPE: str
    CODE_GENDER: str
    FLAG_OWN_CAR: str
    FLAG_OWN_REALTY: str
    NAME_TYPE_SUITE: str | None = None
    NAME_INCOME_TYPE: str
    NAME_EDUCATION_TYPE: str
    NAME_FAMILY_STATUS: str
    NAME_HOUSING_TYPE: str
    OCCUPATION_TYPE: str | None = None
    ORGANIZATION_TYPE: str


@app.get("/")
def home():
    return {
        "message": "Credit Risk Assessment API is running",
        "model_loaded": model is not None,
        "expected_features": len(feature_names)
    }


@app.post("/predict")
def predict(data: ApplicantData):
    try:
        applicant = data.model_dump()

        processed_data = preprocess_applicant(applicant)

        if processed_data.shape[1] != model.n_features_in_:
            raise ValueError("Processed feature count does not match model.")

        probability = float(
            model.predict_proba(processed_data)[0][1]
        )

        return {
            "probability_of_payment_difficulties": round(probability, 4),
            "probability_percentage": round(probability * 100, 2),
            "model": "XGBoost Classifier",
            "interpretation": (
                "Higher estimated probability of payment difficulties"
                if probability >= 0.5
                else "Lower estimated probability of payment difficulties"
            ),
            "disclaimer": (
                "Experimental portfolio model. This result is not a "
                "loan approval or rejection recommendation."
            )
        }

    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))
