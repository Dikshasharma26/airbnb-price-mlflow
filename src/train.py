"""Step 4 - train and compare regression models, track everything in MLflow,
and register the best model in the MLflow Model Registry.

Usage (from the repository root):
    python -m src.train                    # read the data from S3 (default)
    python -m src.train --method s3fs      # read from S3 with s3fs instead of boto3
    python -m src.train --source local --data-path data/raw/listings.csv
"""
import argparse
import json
import tempfile
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import (mean_absolute_error, mean_squared_error,
                             median_absolute_error, r2_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src import config
from src.data_loader import load_data
from src.preprocessing import (FEATURES, build_preprocessor, clean_data,
                               engineer_features, split_features_target)

warnings.filterwarnings("ignore", category=UserWarning)
MLFLOW_MAJOR = int(mlflow.__version__.split(".")[0])


# ------------------------------------------------------------------- models
def get_models() -> dict:
    """name -> (estimator, needs_scaling)."""
    models = {
        "linear_regression": (LinearRegression(), True),
        "ridge_regression": (Ridge(alpha=10.0, random_state=config.RANDOM_STATE), True),
        "random_forest": (RandomForestRegressor(
            n_estimators=300, max_depth=20, min_samples_leaf=2, max_features=0.5,
            n_jobs=-1, random_state=config.RANDOM_STATE), False),
        "hist_gradient_boosting": (HistGradientBoostingRegressor(
            max_iter=500, learning_rate=0.05, max_leaf_nodes=31,
            l2_regularization=1.0, random_state=config.RANDOM_STATE), False),
        "hist_gradient_boosting_tuned": (HistGradientBoostingRegressor(
            max_iter=1200, learning_rate=0.03, max_leaf_nodes=63, min_samples_leaf=40,
            l2_regularization=2.0, early_stopping=True, validation_fraction=0.1,
            n_iter_no_change=50, random_state=config.RANDOM_STATE), False),
    }
    try:  # optional extra model
        from xgboost import XGBRegressor

        models["xgboost"] = (XGBRegressor(
            n_estimators=800, learning_rate=0.03, max_depth=7, subsample=0.8,
            colsample_bytree=0.8, min_child_weight=5, reg_lambda=1.0,
            n_jobs=-1, random_state=config.RANDOM_STATE), False)
    except ImportError:
        print("xgboost not installed - skipping the XGBoost run")
    return models


def build_pipeline(estimator, scale: bool) -> TransformedTargetRegressor:
    """Preprocessing + model, trained on log(price) and predicting dollars."""
    pipe = Pipeline([("preprocess", build_preprocessor(scale_numeric=scale)),
                     ("model", estimator)])
    return TransformedTargetRegressor(regressor=pipe, func=np.log1p,
                                      inverse_func=np.expm1)


# ------------------------------------------------------------------ metrics
def evaluate(y_true, y_pred, prefix: str) -> dict:
    y_pred = np.clip(y_pred, 0, None)
    return {
        f"{prefix}_rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        f"{prefix}_mae": float(mean_absolute_error(y_true, y_pred)),
        f"{prefix}_median_ae": float(median_absolute_error(y_true, y_pred)),
        f"{prefix}_r2": float(r2_score(y_true, y_pred)),
        f"{prefix}_rmse_log": float(np.sqrt(mean_squared_error(np.log1p(y_true), np.log1p(y_pred)))),
    }


def simple_params(estimator) -> dict:
    """MLflow params must be short scalars."""
    out = {}
    for k, v in estimator.get_params(deep=False).items():
        if isinstance(v, (int, float, str, bool)) or v is None:
            out[k] = v
    return out


# ------------------------------------------------------------------ plots
def plot_predictions(y_true, y_pred, title: str, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    lim = max(y_true.max(), y_pred.max())
    axes[0].scatter(y_true, y_pred, s=4, alpha=0.3)
    axes[0].plot([0, lim], [0, lim], "r--", lw=1)
    axes[0].set(xlabel="Actual price ($)", ylabel="Predicted price ($)",
                title=f"{title}: predicted vs actual")
    resid = y_true - y_pred
    axes[1].hist(resid, bins=80)
    axes[1].axvline(0, color="r", ls="--", lw=1)
    axes[1].set(xlabel="Residual (actual - predicted, $)", ylabel="Listings",
                title="Residual distribution")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_importance(imp: pd.DataFrame, title: str, path: Path, top: int = 15) -> None:
    imp = imp.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(imp["feature"], imp["importance_mean"], xerr=imp["importance_std"])
    ax.set(xlabel="Drop in R² when shuffled", title=f"{title}: permutation importance")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_comparison(results: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    r = results.sort_values("test_rmse")
    axes[0].barh(r["model"], r["test_rmse"])
    axes[0].set(xlabel="Test RMSE ($) - lower is better", title="RMSE by model")
    axes[0].invert_yaxis()
    axes[1].barh(r["model"], r["test_r2"])
    axes[1].set(xlabel="Test R² - higher is better", title="R² by model")
    axes[1].invert_yaxis()
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ------------------------------------------------------------------ mlflow
def setup_mlflow() -> str:
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    exp = mlflow.get_experiment_by_name(config.EXPERIMENT_NAME)
    if exp is None:
        config.MLFLOW_ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
        exp_id = mlflow.create_experiment(
            config.EXPERIMENT_NAME,
            artifact_location=config.MLFLOW_ARTIFACT_DIR.as_uri(),
            tags={"project": "StayWise pricing", "task": "regression"},
        )
    else:
        exp_id = exp.experiment_id
    mlflow.set_experiment(config.EXPERIMENT_NAME)
    print(f"MLflow tracking URI: {config.MLFLOW_TRACKING_URI}")
    return exp_id


def log_sklearn_model(model, X_example: pd.DataFrame):
    signature = infer_signature(X_example, model.predict(X_example))
    kwargs = {"name": "model"} if MLFLOW_MAJOR >= 3 else {"artifact_path": "model"}
    return mlflow.sklearn.log_model(model, signature=signature,
                                    input_example=X_example.head(5),
                                    serialization_format="cloudpickle", **kwargs)


def register_best(best: dict) -> None:
    client = MlflowClient()
    name = config.REGISTERED_MODEL_NAME
    mv = mlflow.register_model(best["model_uri"], name)
    client.set_registered_model_alias(name, "champion", mv.version)
    client.update_registered_model(
        name, description="Predicts the nightly price (USD) of an NYC Airbnb listing "
                          "from location, room type, reviews, availability and title features.")
    client.update_model_version(
        name, mv.version,
        description=(f"{best['model']} | test RMSE ${best['test_rmse']:.2f} | "
                     f"MAE ${best['test_mae']:.2f} | R² {best['test_r2']:.3f}"))
    client.set_model_version_tag(name, mv.version, "model_type", best["model"])
    client.set_model_version_tag(name, mv.version, "validation_status", "approved")
    print(f"\nRegistered '{name}' version {mv.version} ({best['model']}) "
          f"with alias @champion")


# ------------------------------------------------------------------ main
def run(source: str, method: str, data_path: str | None) -> pd.DataFrame:
    exp_id = setup_mlflow()

    # ---- data
    raw, data_uri = load_data(source=source, method=method, local_path=data_path)
    clean, clean_report = clean_data(raw)
    data = engineer_features(clean)
    X, y = split_features_target(data)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE)
    print(f"Clean rows: {len(data):,} | train {len(X_train):,} | test {len(X_test):,}")

    config.PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    data.to_csv(config.PROCESSED_DATA_DIR / "listings_clean.csv", index=False)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    data_params = {
        "data_source": data_uri,
        "test_size": config.TEST_SIZE,
        "random_state": config.RANDOM_STATE,
        "price_min": config.PRICE_MIN,
        "price_upper_quantile": config.PRICE_UPPER_QUANTILE,
        "price_upper_cap": round(clean_report["price_upper_cap"], 2),
        "max_minimum_nights": config.MAX_MINIMUM_NIGHTS,
        "target_transform": "log1p",
        "n_features_raw": len(FEATURES),
        "n_train": len(X_train),
        "n_test": len(X_test),
    }

    results = []
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    with mlflow.start_run(run_name=f"model_comparison_{timestamp}") as parent:
        mlflow.set_tags({"stage": "comparison", "data_source": data_uri})
        mlflow.log_params(data_params)
        mlflow.log_dict(clean_report, "data/cleaning_report.json")
        mlflow.log_dict({"features": FEATURES}, "data/features.json")
        try:  # dataset lineage shown in the MLflow UI "Datasets" column
            ds = mlflow.data.from_pandas(X_train.assign(price=y_train.values),
                                         source=data_uri, targets="price",
                                         name="airbnb_nyc_2019_train")
            mlflow.log_input(ds, context="training")
        except Exception as exc:  # older MLflow versions
            print(f"(dataset logging skipped: {exc})")

        for name, (estimator, scale) in get_models().items():
            print(f"\n=== {name} ===")
            try:
                with mlflow.start_run(run_name=name, nested=True) as child:
                    mlflow.set_tags({"model_type": name, "stage": "training",
                                     "data_source": data_uri})
                    mlflow.log_params(data_params)
                    mlflow.log_params({"model": name, "scale_numeric": scale,
                                       **{f"model__{k}": v for k, v in simple_params(estimator).items()}})

                    model = build_pipeline(estimator, scale)
                    t0 = time.time()
                    model.fit(X_train, y_train)
                    train_time = time.time() - t0

                    pred_test = model.predict(X_test)
                    pred_train = model.predict(X_train)
                    metrics = {**evaluate(y_test, pred_test, "test"),
                               **evaluate(y_train, pred_train, "train"),
                               "train_time_sec": train_time}
                    mlflow.log_metrics(metrics)

                    with tempfile.TemporaryDirectory() as tmp:
                        tmp = Path(tmp)
                        plot_predictions(y_test.values, pred_test, name, tmp / "pred_vs_actual.png")
                        sample = X_test.sample(min(3000, len(X_test)), random_state=config.RANDOM_STATE)
                        pi = permutation_importance(model, sample, y_test.loc[sample.index],
                                                    n_repeats=3, random_state=config.RANDOM_STATE,
                                                    scoring="r2", n_jobs=1)
                        imp = (pd.DataFrame({"feature": sample.columns,
                                             "importance_mean": pi.importances_mean,
                                             "importance_std": pi.importances_std})
                               .sort_values("importance_mean", ascending=False))
                        imp.to_csv(tmp / "feature_importance.csv", index=False)
                        plot_importance(imp, name, tmp / "feature_importance.png")
                        (tmp / "metrics.json").write_text(json.dumps(metrics, indent=2))
                        mlflow.log_artifacts(str(tmp), artifact_path="evaluation")

                    info = log_sklearn_model(model, X_test.head(50))
                    print({k: round(v, 3) for k, v in metrics.items() if k.startswith("test")})
                    results.append({"model": name, "run_id": child.info.run_id,
                                    "model_uri": info.model_uri,
                                    "top_feature": imp.iloc[0]["feature"], **metrics})
            except Exception as exc:  # one failing model should not stop the others
                print(f"!! {name} failed: {exc}")

        results_df = pd.DataFrame(results).sort_values("test_rmse").reset_index(drop=True)
        cols = ["model", "test_rmse", "test_mae", "test_median_ae", "test_r2",
                "test_rmse_log", "train_r2", "train_time_sec", "top_feature", "run_id"]
        results_df[cols].to_csv(config.REPORTS_DIR / "model_comparison.csv", index=False)
        plot_comparison(results_df, config.REPORTS_DIR / "model_comparison.png")
        mlflow.log_artifact(str(config.REPORTS_DIR / "model_comparison.csv"), "comparison")
        mlflow.log_artifact(str(config.REPORTS_DIR / "model_comparison.png"), "comparison")

        best = results_df.iloc[0].to_dict()
        mlflow.set_tag("best_model", best["model"])
        mlflow.log_metrics({"best_test_rmse": best["test_rmse"], "best_test_r2": best["test_r2"]})

    print("\nModel comparison (sorted by test RMSE):")
    print(results_df[cols[:-1]].round(3).to_string(index=False))
    register_best(best)
    print(f"\nExperiment id {exp_id}. Start the UI with:\n"
          f"  mlflow ui --backend-store-uri {config.MLFLOW_TRACKING_URI}")
    return results_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Airbnb price models with MLflow")
    parser.add_argument("--source", choices=["s3", "local"], default="s3")
    parser.add_argument("--method", choices=["boto3", "s3fs"], default="boto3",
                        help="Library used to read from S3")
    parser.add_argument("--data-path", default=None, help="Local CSV when --source local")
    args = parser.parse_args()
    run(args.source, args.method, args.data_path)


if __name__ == "__main__":
    main()
