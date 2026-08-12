from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import DATASET_REFERENCE_YEAR

YES_NO = {"Yes": 1, "No": 0}
TRANSPORT_SCORE = {"Low": 0, "Medium": 1, "High": 2}
AMENITIES = ["Gym", "Pool", "Garden", "Clubhouse", "Playground"]


def _clean_text_columns(df: pd.DataFrame) -> pd.DataFrame:
    text_cols = df.select_dtypes(include="object").columns
    for col in text_cols:
        df[col] = df[col].astype(str).str.strip()
    return df


def add_model_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create model-ready features without creating either target."""
    data = df.copy()
    data = _clean_text_columns(data)

    # The supplied dataset uses 2025 as its reference year for Age_of_Property.
    calculated_age = DATASET_REFERENCE_YEAR - data["Year_Built"]
    invalid_age = data["Age_of_Property"].isna() | (data["Age_of_Property"] < 0)
    data.loc[invalid_age, "Age_of_Property"] = calculated_age.loc[invalid_age]

    size = data["Size_in_SqFt"].replace(0, np.nan)
    data["Price_per_SqFt_Rupees"] = (
        data["Price_in_Lakhs"] * 100000 / size
    ).replace([np.inf, -np.inf], np.nan)
    data["Price_per_SqFt_Rupees"] = data["Price_per_SqFt_Rupees"].fillna(
        data["Price_per_SqFt_Rupees"].median()
    )

    amenities = data["Amenities"].fillna("").astype(str)
    data["Amenity_Count"] = amenities.apply(
        lambda value: len({item.strip() for item in value.split(",") if item.strip()})
    )
    for amenity in AMENITIES:
        data[f"Has_{amenity}"] = amenities.str.contains(
            rf"(?:^|,\s*){amenity}(?:\s*,|$)", regex=True, case=False
        ).astype(int)

    data["Parking_Flag"] = data["Parking_Space"].map(YES_NO).fillna(0).astype(int)
    data["Security_Flag"] = data["Security"].map(YES_NO).fillna(0).astype(int)
    data["Transport_Score"] = (
        data["Public_Transport_Accessibility"].map(TRANSPORT_SCORE).fillna(1).astype(int)
    )

    # Keep the anomaly for audit/EDA, but Floor_No and Total_Floors are not model features.
    data["Floor_Data_Anomaly"] = (data["Floor_No"] > data["Total_Floors"]).astype(int)
    return data


def add_targets(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create the assignment's two targets using transparent proxy rules.

    The source dataset has no observed 5-year future prices and no investment labels.
    Therefore these are reproducible project targets, not historical ground truth.
    """
    data = add_model_features(df)

    locality_median_ppsf = data.groupby("Locality")["Price_per_SqFt_Rupees"].transform("median")
    city_median_price = data.groupby("City")["Price_in_Lakhs"].transform("median")

    score = (
        2 * (data["Price_per_SqFt_Rupees"] <= locality_median_ppsf).astype(int)
        + (data["Public_Transport_Accessibility"] == "High").astype(int)
        + data["Parking_Flag"]
        + data["Security_Flag"]
        + (data["Amenity_Count"] >= 3).astype(int)
        + (data["Nearby_Schools"] >= 3).astype(int)
        + (data["Nearby_Hospitals"] >= 2).astype(int)
        + (data["Availability_Status"] == "Ready_to_Move").astype(int)
        + (data["Age_of_Property"] <= 15).astype(int)
        + (data["Price_in_Lakhs"] <= city_median_price).astype(int)
    )
    data["Investment_Score"] = score.astype(int)
    data["Good_Investment"] = (data["Investment_Score"] >= 7).astype(int)

    # Transparent annual appreciation proxy. Values typically stay in a practical band.
    growth = np.full(len(data), 0.065, dtype=float)
    growth += np.select(
        [data["Transport_Score"].eq(2), data["Transport_Score"].eq(1)],
        [0.010, 0.005],
        default=0.0,
    )
    growth += 0.003 * data["Parking_Flag"]
    growth += 0.002 * data["Security_Flag"]
    growth += 0.005 * (data["Amenity_Count"] >= 4).astype(int)
    growth += 0.003 * (data["Nearby_Schools"] >= 3).astype(int)
    growth += 0.003 * (data["Nearby_Hospitals"] >= 2).astype(int)
    growth += 0.004 * (data["Availability_Status"] == "Ready_to_Move").astype(int)
    growth += 0.005 * (data["Age_of_Property"] <= 10).astype(int)
    growth -= 0.004 * (data["Age_of_Property"] > 25).astype(int)
    growth += 0.007 * (data["Price_per_SqFt_Rupees"] <= locality_median_ppsf).astype(int)
    growth = np.clip(growth, 0.04, 0.12)

    data["Estimated_Annual_Growth"] = growth
    data["Future_Price_5Y"] = data["Price_in_Lakhs"] * np.power(1 + growth, 5)
    data["Future_Price_5Y"] = data["Future_Price_5Y"].round(2)
    return data


def build_single_property(raw_values: dict) -> pd.DataFrame:
    """Create one dataframe row from Streamlit form values and engineer model features."""
    row = pd.DataFrame([raw_values])
    return add_model_features(row)
