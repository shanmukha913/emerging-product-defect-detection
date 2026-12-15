"""Chronological category-month complaint-count regression experiments."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import dump
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "processed" / "category_month_features.csv"
DEFAULT_MODEL = PROJECT_ROOT / "models" / "regression" / "category_random_forest.joblib"
DEFAULT_METRICS = PROJECT_ROOT / "reports" / "regression_evaluation.csv"
DEFAULT_FIGURES = PROJECT_ROOT / "reports" / "figures"
LOGGER = logging.getLogger(__name__)

TARGET = "next_month_complaint_count"
CATEGORY = "product_category"
MONTH = "feature_month"
NUMERIC_FEATURES = (
    "current_month_complaint_count_available",
    "current_month_injury_report_count_available",
    "current_month_fire_related_report_count_available",
    "current_month_overheating_report_count_available",
    "complaint_count_previous_month",
    "complaint_count_previous_3_months",
    "complaint_count_previous_6_months",
    "complaint_count_previous_12_months",
    "injury_report_count_previous_month",
    "fire_related_report_count_previous_month",
    "overheating_related_report_count_previous_month",
    "complaint_count_growth_1_month",
    "complaint_count_growth_3_months",
    "complaint_count_growth_6_months",
)
BASELINES = {
    "last_available_month": "current_month_complaint_count_available",
    "previous_3_month_average": "complaint_count_previous_3_months",
    "previous_6_month_average": "complaint_count_previous_6_months",
    "previous_12_month_average": "complaint_count_previous_12_months",
}


def load_category_features(path: Path = DEFAULT_INPUT) -> pd.DataFrame:
    """Load category-month features and validate their time/target columns."""
    if not path.is_file():
        raise FileNotFoundError(f"Category-month features not found: {path}")
    try:
        frame = pd.read_csv(path, low_memory=False)
    except (OSError, UnicodeError, pd.errors.ParserError) as error:
        raise RuntimeError(f"Could not read category-month features: {error}") from error
    required = {CATEGORY, MONTH, "target_month", TARGET, *NUMERIC_FEATURES}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Category-month dataset is missing required columns: {missing}")
    frame[MONTH] = pd.PeriodIndex(frame[MONTH], freq="M")
    frame["target_month"] = pd.PeriodIndex(frame["target_month"], freq="M")
    if not (frame["target_month"] == frame[MONTH] + 1).all():
        raise ValueError("Target month must immediately follow feature month.")
    if frame.duplicated([CATEGORY, MONTH]).any():
        raise ValueError("Duplicate category-month rows found.")
    return frame


def chronological_month_splits(
    frame: pd.DataFrame,
    *,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Split all categories on shared, non-overlapping feature-month boundaries."""
    if not 0 < train_fraction < 1 or not 0 < validation_fraction < 1:
        raise ValueError("Split fractions must be between zero and one.")
    if train_fraction + validation_fraction >= 1:
        raise ValueError("Train and validation fractions must leave a test period.")
    usable = frame.dropna(subset=[*NUMERIC_FEATURES, TARGET]).copy()
    usable = usable.sort_values([MONTH, CATEGORY]).reset_index(drop=True)
    months = pd.PeriodIndex(usable[MONTH].unique(), freq="M").sort_values()
    if len(months) < 6:
        raise ValueError("At least six usable months are required for chronological splits.")
    train_end = max(1, int(np.floor(len(months) * train_fraction)))
    validation_end = max(train_end + 1, int(
        np.floor(len(months) * (train_fraction + validation_fraction))
    ))
    if validation_end >= len(months):
        validation_end = len(months) - 1
    train_months = months[:train_end]
    validation_months = months[train_end:validation_end]
    test_months = months[validation_end:]
    if min(len(train_months), len(validation_months), len(test_months)) == 0:
        raise ValueError("Chronological split produced an empty partition.")

    train = usable.loc[usable[MONTH].isin(train_months)].copy()
    validation = usable.loc[usable[MONTH].isin(validation_months)].copy()
    test = usable.loc[usable[MONTH].isin(test_months)].copy()
    report = {
        "input_rows": len(frame),
        "usable_rows": len(usable),
        "dropped_missing_predictor_or_target_rows": len(frame) - len(usable),
        "unique_usable_months": len(months),
        "train_month_range": (str(train_months[0]), str(train_months[-1])),
        "validation_month_range": (
            str(validation_months[0]),
            str(validation_months[-1]),
        ),
        "test_month_range": (str(test_months[0]), str(test_months[-1])),
        "train_rows": len(train),
        "validation_rows": len(validation),
        "test_rows": len(test),
    }
    if not (train[MONTH].max() < validation[MONTH].min()):
        raise AssertionError("Training and validation months overlap or are out of order.")
    if not (validation[MONTH].max() < test[MONTH].min()):
        raise AssertionError("Validation and test months overlap or are out of order.")
    return train, validation, test, report


def _design_matrix(frame: pd.DataFrame) -> pd.DataFrame:
    """Add known calendar seasonality without using target-derived values."""
    result = frame[[CATEGORY, *NUMERIC_FEATURES]].copy()
    month_of_year = pd.PeriodIndex(frame[MONTH], freq="M").month.to_numpy()
    result["month_of_year_sin"] = np.sin(2 * np.pi * month_of_year / 12)
    result["month_of_year_cos"] = np.cos(2 * np.pi * month_of_year / 12)
    return result


def _metrics(actual: pd.Series, predicted: np.ndarray) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "r2": float(r2_score(actual, predicted)) if len(actual) >= 2 else float("nan"),
    }


def _pipeline(*, max_depth: int | None, min_samples_leaf: int) -> Pipeline:
    preprocessing = ColumnTransformer(
        transformers=[
            ("category", OneHotEncoder(handle_unknown="ignore"), [CATEGORY]),
            ("numeric", "passthrough", [*NUMERIC_FEATURES, "month_of_year_sin", "month_of_year_cos"]),
        ],
        remainder="drop",
    )
    return Pipeline(
        steps=[
            ("preprocessing", preprocessing),
            (
                "regressor",
                RandomForestRegressor(
                    n_estimators=300,
                    max_depth=max_depth,
                    min_samples_leaf=min_samples_leaf,
                    max_features=0.8,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def _plot_metrics(results: pd.DataFrame, path: Path) -> None:
    test_results = results.loc[results["split"].eq("test")].copy()
    figure, axes = plt.subplots(1, 2, figsize=(13, 5))
    for axis, metric, label in zip(
        axes, ("mae", "rmse"), ("MAE (reports)", "RMSE (reports)")
    ):
        ordered = test_results.sort_values(metric)
        axis.barh(ordered["model"], ordered[metric], color="#4472C4")
        axis.set_xlabel(label)
        axis.set_title(f"Test {label}")
        axis.grid(axis="x", alpha=0.25)
    figure.tight_layout()
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def _plot_test_forecasts(
    test: pd.DataFrame,
    predictions: dict[str, np.ndarray],
    path: Path,
) -> None:
    plot = test[[MONTH, TARGET]].copy()
    plot["month"] = pd.PeriodIndex(plot[MONTH], freq="M").to_timestamp()
    plot["actual"] = plot[TARGET].to_numpy()
    for name, predicted in predictions.items():
        plot[name] = predicted
    monthly = plot.groupby("month")[["actual", *predictions]].sum()
    figure, axis = plt.subplots(figsize=(12, 5))
    axis.plot(monthly.index, monthly["actual"], label="Actual", linewidth=2.2)
    for name in predictions:
        axis.plot(monthly.index, monthly[name], label=name.replace("_", " "), alpha=0.85)
    axis.set_title("Category totals by target month — held-out test period")
    axis.set_ylabel("Reports in feature dataset")
    axis.set_xlabel("Target month")
    axis.legend()
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def run_regression(
    *,
    input_path: Path = DEFAULT_INPUT,
    model_path: Path = DEFAULT_MODEL,
    metrics_path: Path = DEFAULT_METRICS,
    figures_dir: Path = DEFAULT_FIGURES,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Tune on a validation window, refit on train+validation, and test once."""
    input_path, model_path, metrics_path, figures_dir = map(
        Path, (input_path, model_path, metrics_path, figures_dir)
    )
    metrics_plot = figures_dir / "regression_test_metrics.png"
    forecast_plot = figures_dir / "regression_test_forecasts.png"
    outputs = (model_path, metrics_path, metrics_plot, forecast_plot)
    existing = [path for path in outputs if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "Refusing to overwrite regression outputs; pass --overwrite: "
            + ", ".join(str(path) for path in existing)
        )
    frame = load_category_features(input_path)
    train, validation, test, split_info = chronological_month_splits(frame)
    train_x, validation_x, test_x = map(_design_matrix, (train, validation, test))
    train_y, validation_y, test_y = train[TARGET], validation[TARGET], test[TARGET]

    candidates = [
        {"max_depth": depth, "min_samples_leaf": leaf}
        for depth in (6, 12, None)
        for leaf in (2, 5)
    ]
    validation_rows = []
    best_pipeline: Pipeline | None = None
    best_params: dict[str, Any] | None = None
    best_mae = float("inf")
    for parameters in candidates:
        model = _pipeline(**parameters)
        model.fit(train_x, train_y)
        prediction = model.predict(validation_x)
        score = _metrics(validation_y, prediction)
        validation_rows.append(
            {
                **parameters,
                "validation_mae": score["mae"],
                "validation_rmse": score["rmse"],
                "validation_r2": score["r2"],
            }
        )
        if score["mae"] < best_mae:
            best_mae = score["mae"]
            best_pipeline = model
            best_params = parameters
    if best_pipeline is None or best_params is None:
        raise RuntimeError("Random Forest validation tuning produced no candidate model.")

    combined_train = pd.concat([train, validation], ignore_index=True)
    final_model = _pipeline(**best_params)
    final_model.fit(_design_matrix(combined_train), combined_train[TARGET])

    result_rows: list[dict[str, Any]] = []
    test_predictions: dict[str, np.ndarray] = {}
    for split_name, split_frame in (("validation", validation), ("test", test)):
        actual = split_frame[TARGET]
        split_predictions: dict[str, np.ndarray] = {
            # The feature month is the latest month available before next month.
            "last_available_month": split_frame[
                BASELINES["last_available_month"]
            ].to_numpy(dtype="float64"),
            **{
                f"previous_{window}_month_average": (
                    split_frame[column].to_numpy(dtype="float64") / window
                )
                for window, column in (
                    (3, BASELINES["previous_3_month_average"]),
                    (6, BASELINES["previous_6_month_average"]),
                    (12, BASELINES["previous_12_month_average"]),
                )
            },
        }
        if split_name == "validation":
            split_predictions["random_forest"] = best_pipeline.predict(
                _design_matrix(split_frame)
            )
        else:
            split_predictions["random_forest"] = final_model.predict(
                _design_matrix(split_frame)
            )
            test_predictions = split_predictions
        for model_name, prediction in split_predictions.items():
            score = _metrics(actual, prediction)
            result_rows.append(
                {"split": split_name, "model": model_name, "n_rows": len(actual), **score}
            )

    results = pd.DataFrame(result_rows)
    validation_candidates = pd.DataFrame(validation_rows).sort_values(
        "validation_mae"
    )
    if not overwrite and metrics_path.exists():
        raise FileExistsError(f"Evaluation results already exist: {metrics_path}")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    dump(final_model, model_path)
    results.to_csv(metrics_path, index=False)
    _plot_metrics(results, metrics_plot)
    _plot_test_forecasts(test, test_predictions, forecast_plot)

    return {
        "split": split_info,
        "best_parameters": best_params,
        "validation_candidates": validation_candidates.to_dict(orient="records"),
        "metrics": results.to_dict(orient="records"),
        "model_path": str(model_path),
        "metrics_path": str(metrics_path),
        "test_forecast_plot": str(forecast_plot),
        "metrics_plot": str(metrics_plot),
        "feature_columns": [CATEGORY, *NUMERIC_FEATURES, "month_of_year_sin", "month_of_year_cos"],
        "model_results": results,
    }
