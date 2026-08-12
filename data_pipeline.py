from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.config import PROCESSED_DATA_PATH, RAW_DATA_PATH
from src.feature_engineering import add_targets

REQUIRED_COLUMNS = {
    "ID", "State", "City", "Locality", "Property_Type", "BHK", "Size_in_SqFt",
    "Price_in_Lakhs", "Price_per_SqFt", "Year_Built", "Furnished_Status",
    "Floor_No", "Total_Floors", "Age_of_Property", "Nearby_Schools",
    "Nearby_Hospitals", "Public_Transport_Accessibility", "Parking_Space",
    "Security", "Amenities", "Facing", "Owner_Type", "Availability_Status",
}


def load_raw_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    df = pd.read_csv(path)
    missing = sorted(REQUIRED_COLUMNS - set(df.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    return df


def prepare_dataset(save: bool = True) -> pd.DataFrame:
    df = load_raw_data()
    df = df.drop_duplicates().copy()
    prepared = add_targets(df)
    if save:
        PROCESSED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        prepared.to_csv(PROCESSED_DATA_PATH, index=False)
    return prepared


def data_quality_summary(df: pd.DataFrame) -> dict:
    return {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "duplicates": int(df.duplicated().sum()),
        "missing_values": int(df.isna().sum().sum()),
        "floor_anomalies": int((df["Floor_No"] > df["Total_Floors"]).sum()),
    }
