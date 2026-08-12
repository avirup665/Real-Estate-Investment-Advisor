from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse
import json
import time
import warnings
from contextlib import nullcontext
import joblib
try:
    import mlflow
    import mlflow.sklearn
    MLFLOW_AVAILABLE = True
except ImportError:
    mlflow = None
    MLFLOW_AVAILABLE = False
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from xgboost import XGBClassifier, XGBRegressor

from src.config import (
    CLASSIFIER_PATH,
    METADATA_PATH,
    MODEL_DIR,
    MODEL_FEATURES,
    RANDOM_STATE,
    REGRESSOR_PATH,
    TEST_SIZE,
)
from src.data_pipeline import prepare_dataset
from src.modeling import build_pipeline

warnings.filterwarnings("ignore", category=UserWarning)


def classification_models():
    return {
        "Logistic Regression": LogisticRegression(max_iter=1200, class_weight="balanced", random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeClassifier(max_depth=14, min_samples_leaf=5, class_weight="balanced", random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=180, max_depth=20, min_samples_leaf=2, n_jobs=-1, class_weight="balanced_subsample", random_state=RANDOM_STATE),
        "Extra Trees": ExtraTreesClassifier(n_estimators=200, max_depth=None, min_samples_leaf=2, n_jobs=-1, class_weight="balanced", random_state=RANDOM_STATE),
        "XGBoost": XGBClassifier(n_estimators=220, max_depth=7, learning_rate=0.07, subsample=0.9, colsample_bytree=0.9, eval_metric="logloss", n_jobs=-1, random_state=RANDOM_STATE, tree_method="hist"),
    }


def regression_models():
    return {
        "Linear Regression": LinearRegression(n_jobs=-1),
        "Ridge": Ridge(alpha=1.0),
        "Decision Tree": DecisionTreeRegressor(max_depth=16, min_samples_leaf=4, random_state=RANDOM_STATE),
        "Random Forest": RandomForestRegressor(n_estimators=180, max_depth=22, min_samples_leaf=2, n_jobs=-1, random_state=RANDOM_STATE),
        "Extra Trees": ExtraTreesRegressor(n_estimators=200, min_samples_leaf=2, n_jobs=-1, random_state=RANDOM_STATE),
        "XGBoost": XGBRegressor(n_estimators=240, max_depth=7, learning_rate=0.07, subsample=0.9, colsample_bytree=0.9, objective="reg:squarederror", n_jobs=-1, random_state=RANDOM_STATE, tree_method="hist"),
    }


def _feature_importance(pipeline, limit=15):
    try:
        names = pipeline.named_steps["preprocessor"].get_feature_names_out()
        model = pipeline.named_steps["model"]
        if hasattr(model, "feature_importances_"):
            values = model.feature_importances_
        elif hasattr(model, "coef_"):
            values = np.abs(np.ravel(model.coef_))
        else:
            return []
        order = np.argsort(values)[::-1][:limit]
        return [{"feature": str(names[i]), "importance": float(values[i])} for i in order]
    except Exception:
        return []


def train_classifier(df: pd.DataFrame):
    X = df[MODEL_FEATURES]
    y = df["Good_Investment"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    results = []
    best = None
    best_score = -np.inf

    if MLFLOW_AVAILABLE:
        mlflow.set_experiment("RealEstate_Classification")
    for name, estimator in classification_models().items():
        start = time.perf_counter()
        pipeline = build_pipeline(estimator)
        run_context = mlflow.start_run(run_name=name) if MLFLOW_AVAILABLE else nullcontext()
        with run_context:
            pipeline.fit(X_train, y_train)
            pred = pipeline.predict(X_test)
            prob = pipeline.predict_proba(X_test)[:, 1] if hasattr(pipeline, "predict_proba") else None
            metrics = {
                "accuracy": accuracy_score(y_test, pred),
                "precision": precision_score(y_test, pred, zero_division=0),
                "recall": recall_score(y_test, pred, zero_division=0),
                "f1": f1_score(y_test, pred, zero_division=0),
                "roc_auc": roc_auc_score(y_test, prob) if prob is not None else float("nan"),
                "training_seconds": time.perf_counter() - start,
            }
            if MLFLOW_AVAILABLE:
                mlflow.log_param("model_name", name)
                mlflow.log_metrics({k: float(v) for k, v in metrics.items() if np.isfinite(v)})
                mlflow.sklearn.log_model(pipeline, name="model")

        row = {"model": name, **{k: float(v) for k, v in metrics.items()}}
        results.append(row)
        print(f"Classifier {name}: F1={metrics['f1']:.4f}, ROC-AUC={metrics['roc_auc']:.4f}")
        if metrics["f1"] > best_score:
            best_score = metrics["f1"]
            cm = confusion_matrix(y_test, pred).tolist()
            roc_data = {}
            if prob is not None:
                fpr, tpr, _ = roc_curve(y_test, prob)
                keep = np.linspace(0, len(fpr) - 1, min(150, len(fpr))).astype(int)
                roc_data = {"fpr": fpr[keep].tolist(), "tpr": tpr[keep].tolist()}
            best = (name, pipeline, metrics, {"confusion_matrix": cm, "roc": roc_data})

    return best, results


def train_regressor(df: pd.DataFrame):
    X = df[MODEL_FEATURES]
    y = df["Future_Price_5Y"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    results = []
    best = None
    best_score = -np.inf

    if MLFLOW_AVAILABLE:
        mlflow.set_experiment("RealEstate_Regression")
    for name, estimator in regression_models().items():
        start = time.perf_counter()
        pipeline = build_pipeline(estimator)
        run_context = mlflow.start_run(run_name=name) if MLFLOW_AVAILABLE else nullcontext()
        with run_context:
            pipeline.fit(X_train, y_train)
            pred = pipeline.predict(X_test)
            rmse = float(np.sqrt(mean_squared_error(y_test, pred)))
            metrics = {
                "mae": mean_absolute_error(y_test, pred),
                "rmse": rmse,
                "r2": r2_score(y_test, pred),
                "training_seconds": time.perf_counter() - start,
            }
            if MLFLOW_AVAILABLE:
                mlflow.log_param("model_name", name)
                mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
                mlflow.sklearn.log_model(pipeline, name="model")

        row = {"model": name, **{k: float(v) for k, v in metrics.items()}}
        results.append(row)
        print(f"Regressor {name}: RMSE={metrics['rmse']:.4f}, R2={metrics['r2']:.4f}")
        if metrics["r2"] > best_score:
            best_score = metrics["r2"]
            n = min(300, len(y_test))
            idx = np.linspace(0, len(y_test) - 1, n).astype(int)
            y_arr = np.asarray(y_test)
            p_arr = np.asarray(pred)
            evaluation = {
                "actual": y_arr[idx].astype(float).tolist(),
                "predicted": p_arr[idx].astype(float).tolist(),
                "residual": (y_arr[idx] - p_arr[idx]).astype(float).tolist(),
            }
            best = (name, pipeline, metrics, evaluation)

    return best, results


def main(sample_size: int | None = None) -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    if not MLFLOW_AVAILABLE:
        print("MLflow is not installed in this environment; training will continue without experiment logging.")
        print("Install requirements-dev.txt to enable MLflow tracking.")
    full_df = prepare_dataset(save=True)
    if sample_size and sample_size < len(full_df):
        selection_df = full_df.sample(sample_size, random_state=RANDOM_STATE).reset_index(drop=True)
        print(f"Comparing candidate models on deterministic sample of {len(selection_df):,} rows")
    else:
        selection_df = full_df
        print(f"Comparing candidate models on full dataset of {len(selection_df):,} rows")

    best_cls, cls_results = train_classifier(selection_df)
    best_reg, reg_results = train_regressor(selection_df)

    cls_name, cls_pipeline, cls_metrics, cls_eval = best_cls
    reg_name, reg_pipeline, reg_metrics, reg_eval = best_reg

    # After model selection, refit the selected pipelines on all available rows for deployment.
    if len(selection_df) < len(full_df):
        print(f"Refitting selected models on full dataset of {len(full_df):,} rows")
        cls_pipeline.fit(full_df[MODEL_FEATURES], full_df["Good_Investment"])
        reg_pipeline.fit(full_df[MODEL_FEATURES], full_df["Future_Price_5Y"])

    joblib.dump(cls_pipeline, CLASSIFIER_PATH, compress=3)
    joblib.dump(reg_pipeline, REGRESSOR_PATH, compress=3)

    metadata = {
        "selection_rows": int(len(selection_df)),
        "final_refit_rows": int(len(full_df)),
        "note": "Candidate metrics are holdout metrics from the model-selection dataset. Saved best pipelines are refit on all available rows.",
        "classification": {
            "best_model": cls_name,
            "metrics": {k: float(v) for k, v in cls_metrics.items()},
            "comparison": cls_results,
            "feature_importance": _feature_importance(cls_pipeline),
            "evaluation": cls_eval,
        },
        "regression": {
            "best_model": reg_name,
            "metrics": {k: float(v) for k, v in reg_metrics.items()},
            "comparison": reg_results,
            "feature_importance": _feature_importance(reg_pipeline),
            "evaluation": reg_eval,
        },
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved classifier: {CLASSIFIER_PATH}")
    print(f"Saved regressor: {REGRESSOR_PATH}")
    print(f"Saved metadata: {METADATA_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and compare real-estate ML models")
    parser.add_argument("--sample-size", type=int, default=None, help="Optional deterministic training sample for faster local runs")
    args = parser.parse_args()
    main(args.sample_size)
