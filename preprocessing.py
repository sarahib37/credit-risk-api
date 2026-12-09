
import joblib
import pandas as pd
import numpy as np

imputer = joblib.load("models/credit_risk_imputer.pkl")
encoder = joblib.load("models/credit_risk_encoder.pkl")
feature_names = joblib.load("models/feature_names.pkl")

numerical_cols = list(imputer.feature_names_in_)
categorical_cols = list(encoder.feature_names_in_)


def preprocess_applicant(data):
    df = pd.DataFrame([data])

    # Separate numerical and categorical features
    numerical_data = df[numerical_cols].copy()
    categorical_data = df[categorical_cols].copy()

    # Impute missing numerical values
    numerical_data = numerical_data.astype(float)
    numerical_array = imputer.transform(numerical_data)

    numerical_df = pd.DataFrame(
        numerical_array,
        columns=numerical_cols
    )

    # Preserve missing categorical values as actual NaN
    categorical_data = categorical_data.replace({None: np.nan})

    # One-hot encode categorical features
    categorical_array = encoder.transform(categorical_data)

    # Convert sparse matrix to a regular NumPy array
    categorical_array = categorical_array.toarray()

    print("Encoder output shape:", categorical_array.shape)

    categorical_df = pd.DataFrame(
        categorical_array,
        columns=encoder.get_feature_names_out(categorical_cols)
    )

    # Combine and restore the exact training feature order
    processed_df = pd.concat(
        [numerical_df, categorical_df],
        axis=1
    )

    processed_df = processed_df.reindex(columns=feature_names)

    # Verify model input dimensions
    if processed_df.shape[1] != 139:
        raise ValueError(
            f"Expected 139 features, got {processed_df.shape[1]}"
        )

    return processed_df
