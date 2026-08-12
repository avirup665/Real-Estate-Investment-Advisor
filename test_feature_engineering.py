import pandas as pd

from src.feature_engineering import add_model_features, add_targets


def sample_row():
    return pd.DataFrame([{
        "ID": 1, "State": "Maharashtra", "City": "Pune", "Locality": "Test Locality",
        "Property_Type": "Apartment", "BHK": 3, "Size_in_SqFt": 1500,
        "Price_in_Lakhs": 120.0, "Price_per_SqFt": 0.08, "Year_Built": 2015,
        "Furnished_Status": "Semi_Furnished", "Floor_No": 3, "Total_Floors": 10,
        "Age_of_Property": 10, "Nearby_Schools": 4, "Nearby_Hospitals": 3,
        "Public_Transport_Accessibility": "High", "Parking_Space": "Yes",
        "Security": "Yes", "Amenities": "Gym, Garden, Clubhouse", "Facing": "East",
        "Owner_Type": "Owner", "Availability_Status": "Ready_to_Move"
    }])


def test_model_features_are_created():
    out = add_model_features(sample_row())
    assert out.loc[0, "Amenity_Count"] == 3
    assert out.loc[0, "Parking_Flag"] == 1
    assert out.loc[0, "Security_Flag"] == 1
    assert out.loc[0, "Transport_Score"] == 2
    assert round(out.loc[0, "Price_per_SqFt_Rupees"], 2) == 8000.00


def test_targets_are_created():
    out = add_targets(sample_row())
    assert out.loc[0, "Good_Investment"] in (0, 1)
    assert out.loc[0, "Future_Price_5Y"] > out.loc[0, "Price_in_Lakhs"]
    assert 0.04 <= out.loc[0, "Estimated_Annual_Growth"] <= 0.12
