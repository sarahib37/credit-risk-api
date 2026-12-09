
from preprocessing import preprocess_applicant

sample_applicant = {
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
    "EXT_SOURCE_1": None,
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

result = preprocess_applicant(sample_applicant)

print("Shape:", result.shape)
print("Number of features:", len(result.columns))
print(result.head())
