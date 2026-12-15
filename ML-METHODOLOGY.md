# CrediScope | Machine Learning Methodology

## 1. Dataset

CrediScope uses the **Home Credit Default Risk** dataset from Kaggle to develop a binary classification model that estimates the probability of loan payment difficulties.

The primary training dataset is `application_train.csv`. It contains applicant-level information, including financial, demographic, employment and credit-related features.

### Target Variable

The prediction target is `TARGET`:

- `0` - No payment difficulties recorded.
- `1` - Payment difficulties recorded.

The objective is to estimate the probability that an applicant belongs to the positive class (`TARGET = 1`).

### Feature Categories

| Category | Example Features | Description |
|---|---|---|
| Financial | `AMT_INCOME_TOTAL`, `AMT_CREDIT`, `AMT_ANNUITY`, `AMT_GOODS_PRICE` | Applicant income and loan information. |
| Demographic | `CODE_GENDER`, `DAYS_BIRTH` | Applicant demographic information. |
| Employment | `DAYS_EMPLOYED`, `OCCUPATION_TYPE` | Employment characteristics. |
| Household | `CNT_CHILDREN`, `CNT_FAM_MEMBERS` | Household composition. |
| Credit-related | `EXT_SOURCE_1`, `EXT_SOURCE_2`, `EXT_SOURCE_3` | External credit-related scores. |
| Application | `NAME_CONTRACT_TYPE`, `NAME_EDUCATION_TYPE`, `NAME_HOUSING_TYPE` | Loan and applicant information. |

The dataset contains both numerical and categorical variables, as well as missing values and an imbalanced target distribution. These characteristics informed the preprocessing and model evaluation approach.

## 2. Exploratory Data Analysis

Exploratory Data Analysis (EDA) was performed to understand the dataset before model development.

The analysis focused on:

- Examining the distribution of the target variable.
- Identifying missing values.
- Understanding numerical feature distributions.
- Investigating outliers and unusually distributed variables.
- Exploring relationships between applicant features and the target.
- Examining categorical feature distributions.

Important numerical features examined included income, credit amount, annuity, age, employment duration and external source scores.

EDA helped identify data quality issues and informed the selection of preprocessing techniques.

## 3. Data Preprocessing

The dataset contains numerical and categorical variables that require different transformations before model training.

### 3.1 Numerical Features

Numerical features include:

- `AMT_INCOME_TOTAL`
- `AMT_CREDIT`
- `AMT_ANNUITY`
- `AMT_GOODS_PRICE`
- `DAYS_BIRTH`
- `DAYS_EMPLOYED`
- `CNT_CHILDREN`

Missing numerical values were handled using a Scikit-learn imputation transformer.

The fitted imputer was saved and reused during inference to maintain consistency between training and prediction.

### 3.2 Categorical Features

Categorical features include:

- `NAME_CONTRACT_TYPE`
- `CODE_GENDER`
- `NAME_EDUCATION_TYPE`
- `NAME_FAMILY_STATUS`
- `NAME_HOUSING_TYPE`
- `OCCUPATION_TYPE`

These variables were transformed using one-hot encoding.

One-hot encoding represents categories as separate binary features, allowing the classifier to process categorical information numerically without introducing artificial numerical rankings.

The fitted encoder was serialized and reused by the backend during prediction.

### 3.3 Feature Alignment

After preprocessing, the model expects a consistent set of 139 features in a specific order.

Feature alignment ensures that incoming applicant data produces the same feature structure expected by the trained classifier.

The feature names and their expected ordering were saved in `feature_names.pkl`.

### 3.4 Saved Preprocessing Artifacts

The following artifacts are used by the deployed application:

| Artifact | Purpose |
|---|---|
| `credit_risk_imputer.pkl` | Saved numerical imputation transformer. |
| `credit_risk_encoder.pkl` | Saved categorical encoding transformer. |
| `feature_names.pkl` | Preserves the expected model feature structure and ordering. |
| `credit_risk_model.pkl` | Trained XGBoost classifier. |

Saving these artifacts ensures that the same preprocessing transformations are applied when the API receives new applicant information.

## 4. Model Selection

The project uses an XGBoost Classifier to solve the binary classification problem.

XGBoost is an implementation of gradient-boosted decision trees. It builds an ensemble of trees sequentially, with subsequent trees improving the predictions of the existing ensemble.

It was selected because gradient-boosted trees are well suited to structured tabular datasets and can learn non-linear relationships and interactions between features.

### 4.1 Model Configuration

The selected XGBoost configuration included:

| Parameter | Value | Purpose |
|---|---:|---|
| `objective` | `binary:logistic` | Binary classification with probability output. |
| `eval_metric` | `auc` | Uses ROC-AUC as the evaluation metric. |
| `learning_rate` | `0.05` | Controls the contribution of each boosting iteration. |
| `max_depth` | `5` | Limits the maximum depth of individual trees. |
| `min_child_weight` | `15` | Controls the minimum child-node weight required for a split. |
| `subsample` | `0.9` | Uses a proportion of training samples during boosting. |
| `random_state` | `42` | Supports reproducibility. |
| `n_jobs` | `-1` | Uses available CPU cores for supported operations. |

### 4.2 Feature Importance

Feature importance analysis identified several influential features, including:

- `EXT_SOURCE_2`
- `EXT_SOURCE_3`
- `CODE_GENDER_M`
- `NAME_EDUCATION_TYPE_Higher education`
- `NAME_INCOME_TYPE_Working`

Feature importance indicates the contribution of features to the model's predictive process. It does not establish causation or explain whether a feature increases or decreases an individual applicant's risk.

## 5. Model Evaluation

### 5.1 Why ROC-AUC?

The primary evaluation metric is the Area Under the Receiver Operating Characteristic Curve (ROC-AUC).

The Home Credit dataset has an imbalanced target distribution, meaning applicants without recorded payment difficulties are more numerous than applicants with payment difficulties.

Accuracy alone may therefore provide a misleading picture of model performance.

ROC-AUC evaluates how effectively the classifier distinguishes between positive and negative examples across different classification thresholds.

### 5.2 Understanding the ROC Curve

The Receiver Operating Characteristic (ROC) curve plots:

- **True Positive Rate (TPR):** The proportion of actual positive cases correctly identified.
- **False Positive Rate (FPR):** The proportion of actual negative cases incorrectly classified as positive.

The formulas are:

\[
TPR = \frac{TP}{TP+FN}
\]

\[
FPR = \frac{FP}{FP+TN}
\]

Where:

- `TP` = True Positives
- `TN` = True Negatives
- `FP` = False Positives
- `FN` = False Negatives

The Area Under the ROC Curve summarizes the classifier's ability to rank positive examples above negative examples.

An ROC-AUC of 0.5 represents random ranking, while a value closer to 1.0 indicates stronger discrimination.

### 5.3 CrediScope Evaluation Result

The reported validation ROC-AUC during development was approximately:

**0.676**

This indicates that the model demonstrates some ability to distinguish between applicants with and without recorded payment difficulties, although its discriminatory performance remains limited.

ROC-AUC is not the same as accuracy. A score of 0.676 does not mean that 67.6% of predictions are correct.

The result should be interpreted as a measure of ranking performance rather than a guarantee of accurate individual probability estimates.

### 5.4 ROC-AUC Calculation

The evaluation uses predicted probabilities for the positive class rather than hard class predictions.

Example:

```python
from sklearn.metrics import roc_auc_score

# Actual validation labels
y_true = y_valid

# Predicted probabilities for TARGET = 1
y_prob = model.predict_proba(X_valid)[:, 1]

# Calculate ROC-AUC
roc_auc = roc_auc_score(y_true, y_prob)

print(f"ROC-AUC: {roc_auc:.4f}")
```

The `[:, 1]` selection extracts the probability of payment difficulties.

### 5.5 Additional Evaluation Considerations

Other useful evaluation metrics for an imbalanced classification problem include:

- **Precision:** Measures how many predicted positive cases are actually positive.
- **Recall:** Measures how many actual positive cases the model identifies.
- **F1-score:** Combines precision and recall.
- **PR-AUC:** Evaluates the precision-recall trade-off, particularly useful for minority-class performance.

These metrics can complement ROC-AUC when assessing the model.

## 6. Inference Pipeline

During prediction, the backend applies the saved preprocessing artifacts before passing the transformed data to the classifier.

The inference process follows these steps:

1. Receive applicant information through the FastAPI prediction endpoint.
2. Validate the request using the backend's Pydantic request model.
3. Separate numerical and categorical inputs.
4. Apply the saved numerical imputer.
5. Apply the saved categorical encoder.
6. Align the transformed features with the expected 139-feature structure.
7. Pass the processed features to the XGBoost classifier.
8. Generate the probability of payment difficulties using `predict_proba()`.
9. Return the prediction and its interpretation as a JSON response.

## 7. Limitations

CrediScope is an experimental machine learning portfolio project.

Its limitations include:

- The model is trained on historical data and may not generalize to current lending populations.
- Class imbalance can affect the interpretation of evaluation results.
- Feature importance does not establish causation.
- Predicted probabilities may require separate calibration assessment.
- The model has not been validated for production credit underwriting.
- Potential bias in the training data may be reflected in model predictions.

The output should not be used as the sole basis for approving, rejecting or pricing a loan.

## 8. Future Improvements

Potential improvements include:

- More comprehensive hyperparameter optimization.
- Additional model comparisons using consistent validation procedures.
- Precision, recall and PR-AUC evaluation.
- Probability calibration assessment.
- Model explainability using SHAP.
- Fairness and bias evaluation.
- Automated preprocessing and model tests.
- Model monitoring and performance tracking.

---

**Project:** CrediScope | Credit Risk Assessment

**Backend:** https://github.com/sarahib37/credit-risk-api

**Frontend:** https://github.com/sarahib37/Credit-Risk

**Live Application:** https://credit-risk-liart.vercel.app/
