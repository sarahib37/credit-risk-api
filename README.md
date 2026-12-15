# CrediScope | Credit Risk Assessment API

A machine learning-powered REST API that estimates the probability of loan payment difficulties using applicant financial and demographic information.

**Live API:** https://credit-risk-api-qvc8.vercel.app/  
**Interactive application:** https://credit-risk-liart.vercel.app/  
**Frontend repository:** https://github.com/sarahib37/Credit-Risk

---

## 1\. Project Overview

CrediScope is an experimental credit risk assessment system developed to demonstrate how machine learning models can be integrated into a web-based financial assessment workflow.

The backend exposes a REST API built with FastAPI. It accepts structured applicant information, applies the same preprocessing transformations used during model development, and generates a probability estimate using a trained XGBoost classifier.

The API is designed to work with a separate Next.js frontend, where applicant information can be submitted and prediction results displayed.

This project is an independent portfolio prototype, not a production lending or credit decision system.

## 2\. Problem, Approach and Result

### Problem

Financial institutions need ways to assess potential repayment difficulties when evaluating loan applications. Machine learning provides an approach for identifying patterns in historical application data and estimating the likelihood of payment difficulties.

The objective of this project was to develop a binary classification model and expose its predictions through an accessible API.

### Approach

The project uses the Home Credit Default Risk dataset from Kaggle.

The development process involved:

- Exploratory data analysis to understand applicant characteristics, missing values, distributions and relationships between variables.
- Data preprocessing, including numerical imputation and categorical encoding.
- Feature preparation to ensure consistency between model training and inference.
- Training and evaluation of classification models.
- Selection and tuning of an XGBoost classifier.
- Serialization of the trained model and preprocessing artifacts.
- Development of a FastAPI service to accept applicant data and return prediction probabilities.

### Result

The trained model was integrated into a deployed FastAPI service.

The API:

- Accepts structured applicant information.
- Applies the saved preprocessing transformations.
- Produces a probability estimate for payment difficulties.
- Returns a human-readable interpretation alongside the numerical prediction.
- Is connected to a separately deployed Next.js frontend.

The reported validation ROC-AUC during model development was approximately **0.676**. This figure should be checked against the final evaluation output before being treated as the definitive published result.

## 3\. System Architecture

``` text
                 Applicant Information
                          |
                          v
               Next.js Frontend
                          |
                    HTTP POST
                          |
                          v
                 FastAPI Backend
                          |
                          v
               Pydantic Validation
                          |
                          v
              Applicant Preprocessing
                          |
              +-----------+-----------+
              |                       |
              v                       v
        Numerical Imputer       Categorical Encoder
              |                       |
              +-----------+-----------+
                          |
                          v
                Feature Alignment
                  (139 features)
                          |
                          v
                 XGBoost Classifier
                          |
                          v
                Prediction Probability
                          |
                          v
                JSON API Response
                          |
                          v
                 Next.js Frontend
```

The frontend and backend are maintained in separate repositories and deployed independently.

## 4\. Machine Learning Model

| Component | Implementation |
| --- | --- |
| Dataset | Home Credit Default Risk |
| Dataset source | Kaggle |
| Problem type | Binary classification |
| Target variable | `TARGET` |
| Model | XGBoost Classifier |
| Evaluation metric | ROC-AUC |
| Numerical preprocessing | Scikit-learn imputation |
| Categorical preprocessing | Scikit-learn one-hot encoding |
| Inference | `predict_proba()` |

### Target variable

The model predicts the likelihood of payment difficulties:

- `0` - No payment difficulties.
- `1` - Payment difficulties.

### Model configuration

The selected XGBoost configuration included:

| Parameter | Value |
| --- | ---: |
| Objective | `binary:logistic` |
| Evaluation metric | `auc` |
| Learning rate | `0.05` |
| Maximum depth | `5` |
| Minimum child weight | `15` |
| Subsample | `0.9` |
| Random state | `42` |

### Evaluation

ROC-AUC was selected as the primary evaluation metric because it measures how effectively a binary classifier distinguishes between the two target classes across different classification thresholds.

A reported validation ROC-AUC of approximately 0.676 was achieved during development. This is an experimental result and should not be interpreted as evidence of production lending performance.

## 5\. Technology Stack

- **Python 3.12** — Backend development.
- **FastAPI** — REST API framework.
- **Pydantic** — Request data validation.
- **Pandas and NumPy** — Data manipulation.
- **Scikit-learn** — Data preprocessing.
- **XGBoost** — Classification model.
- **Joblib** — Serialization and loading of trained artifacts.
- **Vercel** — API deployment.

## 6\. Repository Structure

``` text
credit-risk-api/
│
├── models/
│   ├── credit_risk_model.pkl
│   ├── credit_risk_imputer.pkl
│   ├── credit_risk_encoder.pkl
│   └── feature_names.pkl
│
├── main.py
├── preprocessing.py
├── test_preprocessing.py
├── inspect_models.py
├── requirements.txt
├── .python-version
└── .gitignore
```

### Key files

| File | Responsibility |
| --- | --- |
| `main.py` | FastAPI application, request schema and prediction endpoint. |
| `preprocessing.py` | Numerical imputation, categorical encoding and feature alignment. |
| `test_preprocessing.py` | Sample-data preprocessing smoke test. |
| `inspect_models.py` | Inspection of saved model artifacts. |
| `models/` | Serialized model and preprocessing artifacts. |
| `requirements.txt` | Python dependencies. |

## 7\. API Reference

### Base URL

``` text
https://credit-risk-api-qvc8.vercel.app
```

### Health endpoint

`GET /`

Checks whether the API is running and reports the model loading status and expected feature count.

Example response:

``` json
{
  "message": "Credit Risk Assessment API is running",
  "model_loaded": true,
  "expected_features": 139
}
```

### Prediction endpoint

`POST /predict`

Accepts applicant information and returns the estimated probability of payment difficulties.

**Request body**

``` json
{
  "CNT_CHILDREN": 0,
  "AMT_INCOME_TOTAL": 180000,
  "AMT_CREDIT": 500000,
  "AMT_ANNUITY": 25000,
  "AMT_GOODS_PRICE": 450000,
  "REGION_POPULATION_RELATIVE": 0.018,
  "DAYS_BIRTH": -12000,
  "DAYS_EMPLOYED": -1500,
  "DAYS_REGISTRATION": -2000,
  "FLAG_PHONE": 1,
  "FLAG_EMAIL": 0,
  "AMT_REQ_CREDIT_BUREAU_HOUR": 0,
  "AMT_REQ_CREDIT_BUREAU_DAY": 0,
  "AMT_REQ_CREDIT_BUREAU_WEEK": 0,
  "AMT_REQ_CREDIT_BUREAU_MON": 0,
  "AMT_REQ_CREDIT_BUREAU_QRT": 0,
  "AMT_REQ_CREDIT_BUREAU_YEAR": 1,
  "EXT_SOURCE_1": null,
  "EXT_SOURCE_2": 0.5,
  "EXT_SOURCE_3": 0.6,
  "NAME_CONTRACT_TYPE": "Cash loans",
  "CODE_GENDER": "M",
  "FLAG_OWN_CAR": "Y",
  "FLAG_OWN_REALTY": "Y",
  "NAME_TYPE_SUITE": "Unaccompanied",
  "NAME_INCOME_TYPE": "Working",
  "NAME_EDUCATION_TYPE": "Higher education",
  "NAME_FAMILY_STATUS": "Married",
  "NAME_HOUSING_TYPE": "House / apartment",
  "OCCUPATION_TYPE": "Laborers",
  "ORGANIZATION_TYPE": "Business Entity Type 3"
}
```

The API also supports optional fields and defaults defined by its Pydantic request model. The example above supplies all available fields.

**Example response**

``` json
{
  "probability_of_payment_difficulties": 0.0572,
  "probability_percentage": 5.72,
  "model": "XGBoost Classifier",
  "interpretation": "Lower estimated probability of payment difficulties",
  "disclaimer": "Experimental portfolio model. This result is not a loan approval or rejection recommendation."
}
```

The probability values above illustrate the response format; actual results depend on the submitted applicant information.

### API documentation

FastAPI automatically generates interactive API documentation.

- Swagger UI: `/docs`
- ReDoc: `/redoc`

For the deployed service, visit:

https://credit-risk-api-qvc8.vercel.app/docs

## 8\. Running Locally

### Prerequisites

- Python 3.12
- Git
- pip

### Clone the repository

``` bash
git clone https://github.com/sarahib37/credit-risk-api.git

cd credit-risk-api
```

### Create a virtual environment

``` bash
python -m venv .venv
```

Activate it:

**Windows**

``` bash
.venv\Scripts\activate
```

**macOS/Linux**

``` bash
source .venv/bin/activate
```

### Install dependencies

``` bash
pip install -r requirements.txt
```

### Start the API

``` bash
uvicorn main:app --reload
```

The API will be available at:

``` text
http://127.0.0.1:8000
```

Open the interactive documentation at:

``` text
http://127.0.0.1:8000/docs
```

The serialized model and preprocessing artifacts in `models/` must be present for the application to load successfully.

## 9\. Testing

Run the existing preprocessing smoke test:

``` bash
python test_preprocessing.py
```

This script processes a sample applicant and displays the resulting feature dimensions.

The current script is a smoke test rather than a full pytest suite. More comprehensive automated tests for input validation, missing values, feature alignment and prediction responses are planned.

## 10\. Deployment

The backend is deployed independently on Vercel.

**Production API:**  
https://credit-risk-api-qvc8.vercel.app/

The frontend is maintained separately:

https://github.com/sarahib37/Credit-Risk

The frontend communicates with the backend through the `/predict` endpoint.

## 11\. Limitations and Responsible Use

CrediScope is an experimental machine learning portfolio project.

Important limitations include:

- Model performance is based on a historical dataset and may not generalize to current lending populations.
- Predictions can reflect biases present in the training data.
- A probability estimate is not a guarantee of repayment or default.
- The model has not been established as suitable for real-world lending decisions.
- The API does not provide a complete credit underwriting or regulatory compliance workflow.

The output should not be used as the sole basis for approving, rejecting or pricing a loan.

## 12\. Future Improvements

- Expand automated testing with pytest.
- Improve API error handling and structured logging.
- Add stronger input validation and domain constraints.
- Add model monitoring and performance tracking.
- Document model explainability and feature importance.
- Evaluate fairness and potential bias across applicant groups.
- Improve deployment observability and operational reliability.

---

**Project:** CrediScope | Credit Risk Assessment

**Backend repository:** https://github.com/sarahib37/credit-risk-api

**Frontend repository:** https://github.com/sarahib37/Credit-Risk

**Live application:** https://credit-risk-liart.vercel.app/

Developed as an independent machine learning and software engineering portfolio project.
