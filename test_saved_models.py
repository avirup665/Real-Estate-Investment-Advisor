import joblib
import pandas as pd

from src.config import CLASSIFIER_PATH, MODEL_FEATURES, REGRESSOR_PATH
from src.feature_engineering import build_single_property


def test_saved_models_predict_one_property():
    cls = joblib.load(CLASSIFIER_PATH)
    reg = joblib.load(REGRESSOR_PATH)
    raw = {
        "ID": 0, "State": "Maharashtra", "City": "Pune", "Locality": "Wakad",
        "Property_Type": "Apartment", "BHK": 3, "Size_in_SqFt": 1500,
        "Price_in_Lakhs": 120.0, "Price_per_SqFt": 0.0, "Year_Built": 2015,
        "Furnished_Status": "Semi_Furnished", "Floor_No": 1, "Total_Floors": 1,
        "Age_of_Property": 10, "Nearby_Schools": 4, "Nearby_Hospitals": 3,
        "Public_Transport_Accessibility": "High", "Parking_Space": "Yes",
        "Security": "Yes", "Amenities": "Gym, Garden, Clubhouse", "Facing": "East",
        "Owner_Type": "Owner", "Availability_Status": "Ready_to_Move"
    }
    X = build_single_property(raw)[MODEL_FEATURES]
    assert int(cls.predict(X)[0]) in (0, 1)
    assert 0.0 <= float(cls.predict_proba(X)[0, 1]) <= 1.0
    assert float(reg.predict(X)[0]) > 0.0
