from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import pandas as pd

from src.config import CLASSIFIER_PATH, MODEL_FEATURES, RAW_DATA_PATH, REGRESSOR_PATH
from src.feature_engineering import build_single_property


def main() -> None:
    problems: list[str] = []

    if not RAW_DATA_PATH.exists():
        problems.append(f"Dataset is missing: {RAW_DATA_PATH}")
    else:
        raw = pd.read_csv(RAW_DATA_PATH, nrows=5)
        print(f"[OK] Dataset found: {RAW_DATA_PATH}")
        print(f"[OK] Dataset columns detected: {len(raw.columns)}")

    for label, path in (("Classifier", CLASSIFIER_PATH), ("Regressor", REGRESSOR_PATH)):
        if not path.exists():
            problems.append(f"{label} is missing: {path}")
        else:
            print(f"[OK] {label} found: {path.name}")

    if not problems:
        classifier = joblib.load(CLASSIFIER_PATH)
        regressor = joblib.load(REGRESSOR_PATH)
        sample = {
            "ID": 0,
            "State": "Maharashtra",
            "City": "Pune",
            "Locality": "Wakad",
            "Property_Type": "Apartment",
            "BHK": 3,
            "Size_in_SqFt": 1500,
            "Price_in_Lakhs": 120.0,
            "Price_per_SqFt": 0.0,
            "Year_Built": 2015,
            "Furnished_Status": "Semi_Furnished",
            "Floor_No": 1,
            "Total_Floors": 1,
            "Age_of_Property": 10,
            "Nearby_Schools": 4,
            "Nearby_Hospitals": 3,
            "Public_Transport_Accessibility": "High",
            "Parking_Space": "Yes",
            "Security": "Yes",
            "Amenities": "Gym, Garden, Clubhouse",
            "Facing": "East",
            "Owner_Type": "Owner",
            "Availability_Status": "Ready_to_Move",
        }
        X = build_single_property(sample)[MODEL_FEATURES]
        cls_pred = int(classifier.predict(X)[0])
        reg_pred = float(regressor.predict(X)[0])
        print(f"[OK] Saved classifier prediction: {cls_pred}")
        print(f"[OK] Saved regressor prediction: {reg_pred:.2f} lakhs")

    if problems:
        print("\nProject check failed:")
        for problem in problems:
            print(f" - {problem}")
        raise SystemExit(1)

    print("\nProject check passed. The folder is ready to run in VS Code.")


if __name__ == "__main__":
    main()
