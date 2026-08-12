from src.config import CATEGORICAL_FEATURES, MODEL_FEATURES, NUMERIC_FEATURES


def test_feature_lists_are_consistent():
    assert MODEL_FEATURES == NUMERIC_FEATURES + CATEGORICAL_FEATURES
    assert "Investment_Score" not in MODEL_FEATURES
    assert "Good_Investment" not in MODEL_FEATURES
    assert "Future_Price_5Y" not in MODEL_FEATURES
    assert "Floor_No" not in MODEL_FEATURES
    assert "Total_Floors" not in MODEL_FEATURES
