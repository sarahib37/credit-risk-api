
import joblib

model = joblib.load("models/credit_risk_model.pkl")
imputer = joblib.load("models/credit_risk_imputer.pkl")
encoder = joblib.load("models/credit_risk_encoder.pkl")
feature_names = joblib.load("models/feature_names.pkl")

print("\n--- MODEL ---")
print("Expected features:", model.n_features_in_)

print("\n--- IMPUTER ---")
print("Input columns:")
print(getattr(imputer, "feature_names_in_", "Not stored"))
print("Number of imputed columns:", len(imputer.statistics_))

print("\n--- ENCODER ---")
print("Input columns:")
print(getattr(encoder, "feature_names_in_", "Not stored"))

print("\nEncoded feature names:")
print(encoder.get_feature_names_out())

print("\n--- FINAL MODEL FEATURES ---")
print("Number of features:", len(feature_names))
print(feature_names)

print("\n--- IMPUTER CONFIGURATION ---")
print("Strategy:", imputer.strategy)
print("Statistics:", imputer.statistics_)

print("\n--- ENCODER CONFIGURATION ---")
print("Handle unknown:", encoder.handle_unknown)
print("Categories:")

for column, categories in zip(
    encoder.feature_names_in_,
    encoder.categories_
):
    print(f"\n{column}:")
    print(categories)