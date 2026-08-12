from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_pipeline import data_quality_summary, load_raw_data, prepare_dataset


def main() -> None:
    raw = load_raw_data()
    print("Raw data quality:", data_quality_summary(raw))
    cleaned = prepare_dataset(save=True)
    print("Processed shape:", cleaned.shape)
    print("Good Investment distribution:")
    print(cleaned["Good_Investment"].value_counts(normalize=True).round(4))
    print("Saved cleaned dataset to data/processed/cleaned_data.csv")


if __name__ == "__main__":
    main()
