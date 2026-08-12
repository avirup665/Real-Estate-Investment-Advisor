from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "india_housing_prices.csv"
PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "cleaned_data.csv"
MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports"

CLASSIFIER_PATH = MODEL_DIR / "classification_pipeline.joblib"
REGRESSOR_PATH = MODEL_DIR / "regression_pipeline.joblib"
METADATA_PATH = MODEL_DIR / "model_metadata.json"

DATASET_REFERENCE_YEAR = 2025
RANDOM_STATE = 42
TEST_SIZE = 0.20

NUMERIC_FEATURES = [
    "BHK",
    "Size_in_SqFt",
    "Price_in_Lakhs",
    "Age_of_Property",
    "Nearby_Schools",
    "Nearby_Hospitals",
    "Price_per_SqFt_Rupees",
    "Amenity_Count",
    "Transport_Score",
    "Parking_Flag",
    "Security_Flag",
    "Has_Gym",
    "Has_Pool",
    "Has_Garden",
    "Has_Clubhouse",
    "Has_Playground",
]

CATEGORICAL_FEATURES = [
    "State",
    "City",
    "Locality",
    "Property_Type",
    "Furnished_Status",
    "Facing",
    "Owner_Type",
    "Availability_Status",
]

MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
