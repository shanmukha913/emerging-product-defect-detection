"""Compare Gradient Boosting with existing category-count forecasting baselines."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import dump, load
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.regression import (
    BASELINES,
    CATEGORY,
    DEFAULT_INPUT,
    DEFAULT_MODEL as RANDOM_FOREST_MODEL,
    DEFAULT_METRICS as RANDOM_FOREST_METRICS,
    NUMERIC_FEATURES,
    TARGET,
    _design_matrix,
    chronological_month_splits,
    load_category_features,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = (
    PROJECT_ROOT / "models" / "regression" / "category_gradient_boosting.joblib"
)
DEFAULT_REPORTS = PROJECT_ROOT / "reports"
DEFAULT_FIGURES = DEFAULT_REPORTS / "figures"
LOGGER = logging.getLogger(__name__)

MODEL_NAMES = (
    "gradient_boosting",
    "random_forest",
    "previous_3_month_average",
    "previous_6_month_average",
    "previous_12_month_average",
)

OUTPUT_PATHS = (
    DEFAULT_MODEL,
    DEFAULT_REPORTS / "gradient_boosting_comparison.csv",
    DEFAULT_REPORTS / "gradient_boosting_validation_tuning.csv",
    DEFAULT_REPORTS / "gradient_boosting_feature_importance.csv",
    DEFAULT_REPORTS / "gradient_boosting_feature_importance.md",
    DEFAULT_REPORTS / "gradient_boosting_evaluation_report.md",
    DEFAULT_FIGURES / "gradient_boosting_actual_vs_predicted.png",
    DEFAULT_FIGURES / "gradient_boosting_residual_analysis.png",
    DEFAULT_FIGURES / "gradient_boosting_feature_importance.png",
)


def _pipeline(
    *,
    n_estimators: int,
    learning_rate: float,
    max_depth: int,
    min_samples_leaf: int,
) -> Pipeline:
    """Create one-hot category and passthrough numeric preprocessing pipeline."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("category", OneHotEncoder(handle_unknown="ignore"), [CATEGORY]),
            (
                "numeric",
                "passthrough",
                [*NUMERIC_FEATURES, "month_of_year_sin", "month_of_year_cos"],
            ),
        ],
        remainder="drop",
    )
    return Pipeline(
        steps=[
            ("preprocessing", preprocessor),
            (
                "regressor",
                GradientBoostingRegressor(
                    n_estimators=n_estimators,
                    learning_rate=learning_rate,
                    max_depth=max_depth,
                    min_samples_leaf=min_samples_leaf,
                    loss="squared_error",
                    random_state=42,
                ),
            ),
        ]
    )


def _regression_metrics(actual: pd.Series, predicted: np.ndarray) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "r2": float(r2_score(actual, predicted)) if len(actual) >= 2 else float("nan"),
    }


def _validation_grid() -> list[dict[str, Any]]:
    """Return a modest, explicit grid to be selected by validation MAE only."""
    return [
        {
            "n_estimators": n_estimators,
            "learning_rate": learning_rate,
            "max_depth": max_depth,
            "min_samples_leaf": min_samples_leaf,
        }
        for n_estimators in (100, 200)
        for learning_rate in (0.03, 0.1)
        for max_depth in (2, 3)
        for min_samples_leaf in (3, 5)
    ]


def _feature_importance(model: Pipeline) -> pd.DataFrame:
    preprocessor = model.named_steps["preprocessing"]
    regressor = model.named_steps["regressor"]
    names = preprocessor.get_feature_names_out()
    if len(names) != len(regressor.feature_importances_):
        raise RuntimeError("Feature names do not align with Gradient Boosting importances.")
    records = []
    for name, importance in zip(names, regressor.feature_importances_):
        prefix, _, feature = str(name).partition("__")
        if prefix == "category":
            group = CATEGORY
        elif feature in ("month_of_year_sin", "month_of_year_cos"):
            group = "calendar_seasonality"
        else:
            group = feature
        records.append(
            {
                "encoded_feature": str(name),
                "feature_group": group,
                "importance": float(importance),
            }
        )
    return pd.DataFrame(records).sort_values(
        "importance", ascending=False, ignore_index=True
    )


def _plot_actual_vs_predicted(
    actual: pd.Series,
    gb_prediction: np.ndarray,
    rf_prediction: np.ndarray,
    path: Path,
) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True, sharey=True)
    for axis, predicted, title, color in (
        (axes[0], gb_prediction, "Gradient Boosting", "#4472C4"),
        (axes[1], rf_prediction, "Random Forest", "#ED7D31"),
    ):
        axis.scatter(actual, predicted, alpha=0.55, s=22, color=color, edgecolors="none")
        lower = min(float(actual.min()), float(predicted.min()))
        upper = max(float(actual.max()), float(predicted.max()))
        axis.plot([lower, upper], [lower, upper], linestyle="--", color="black", linewidth=1)
        axis.set_title(title)
        axis.set_xlabel("Actual next-month report count")
        axis.grid(alpha=0.2)
    axes[0].set_ylabel("Predicted next-month report count")
    figure.suptitle("Held-out test: actual vs predicted (same category-month rows)")
    figure.tight_layout()
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def _plot_residuals(
    actual: pd.Series,
    gb_prediction: np.ndarray,
    rf_prediction: np.ndarray,
    path: Path,
) -> None:
    gb_residuals = actual.to_numpy(dtype="float64") - gb_prediction
    rf_residuals = actual.to_numpy(dtype="float64") - rf_prediction
    figure, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].scatter(gb_prediction, gb_residuals, alpha=0.55, s=22, color="#4472C4")
    axes[0].axhline(0, color="black", linestyle="--", linewidth=1)
    axes[0].set_title("Gradient Boosting residuals vs prediction")
    axes[0].set_xlabel("Predicted count")
    axes[0].set_ylabel("Residual (actual - predicted)")
    axes[0].grid(alpha=0.2)
    bins = max(10, min(40, int(np.sqrt(len(gb_residuals)))))
    axes[1].hist(gb_residuals, bins=bins, alpha=0.6, label="Gradient Boosting")
    axes[1].hist(rf_residuals, bins=bins, alpha=0.55, label="Random Forest")
    axes[1].axvline(0, color="black", linestyle="--", linewidth=1)
    axes[1].set_title("Held-out residual distributions")
    axes[1].set_xlabel("Residual (actual - predicted)")
    axes[1].set_ylabel("Category-month rows")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.2)
    figure.tight_layout()
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def _plot_importance(importance: pd.DataFrame, path: Path) -> None:
    top = importance.head(20).sort_values("importance")
    figure, axis = plt.subplots(figsize=(10, 7))
    axis.barh(top["encoded_feature"], top["importance"], color="#70AD47")
    axis.set_xlabel("Feature importance")
    axis.set_title("Gradient Boosting: top encoded feature importances")
    axis.grid(axis="x", alpha=0.2)
    figure.tight_layout()
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def _markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "_No results._"
    values = frame.copy()
    for column in values.select_dtypes(include="number").columns:
        values[column] = values[column].map(
            lambda value: (
                f"{value:,.0f}"
                if pd.notna(value) and float(value).is_integer()
                else (f"{value:,.4f}" if pd.notna(value) else "NA")
            )
        )
    columns = [str(column) for column in values.columns]
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in values.itertuples(index=False, name=None):
        lines.append(
            "| "
            + " | ".join(
                str(value).replace("|", "\\|").replace("\n", " ") for value in row
            )
            + " |"
        )
    return "\n".join(lines)


def _write_reports(
    *,
    report_path: Path,
    importance_report_path: Path,
    comparison: pd.DataFrame,
    tuning: pd.DataFrame,
    importance: pd.DataFrame,
    split_info: dict[str, Any],
    parameters: dict[str, Any],
    gb_model_path: Path,
    rf_model_path: Path,
) -> None:
    comparison_sorted = comparison.sort_values("mae")
    gb_result = comparison.loc[comparison["model"].eq("gradient_boosting")].iloc[0]
    rf_result = comparison.loc[comparison["model"].eq("random_forest")].iloc[0]
    best_baseline = comparison.loc[
        comparison["model"].str.startswith("previous_")
    ].sort_values("mae").iloc[0]
    if gb_result["mae"] < rf_result["mae"]:
        rf_comparison = (
            f"Gradient Boosting improved test MAE relative to Random Forest by "
            f"{float(rf_result['mae'] - gb_result['mae']):.3f} report-count units."
        )
    else:
        rf_comparison = (
            f"Gradient Boosting did not improve test MAE relative to Random Forest; "
            f"its MAE was higher by {float(gb_result['mae'] - rf_result['mae']):.3f}."
        )
    if gb_result["mae"] < best_baseline["mae"]:
        baseline_comparison = (
            f"Gradient Boosting also beat the best rolling-average baseline "
            f"({best_baseline['model']}, MAE={float(best_baseline['mae']):.3f})."
        )
    else:
        baseline_comparison = (
            f"Gradient Boosting did not beat the best rolling-average baseline "
            f"({best_baseline['model']}, MAE={float(best_baseline['mae']):.3f})."
        )

    top_features = importance.head(20)
    importance_markdown = [
        "# Gradient Boosting Feature Importance",
        "",
        "Importances are impurity-based feature importance values from the final Gradient Boosting model fit on training plus validation rows. They indicate how the fitted model used its encoded inputs; they do not establish causal importance or generalizable predictors.",
        "",
        f"- Test period: {split_info['test_month_range'][0]}–{split_info['test_month_range'][1]}.",
        f"- Selected parameters: `{parameters}`.",
        f"- Model artifact: `{gb_model_path}`.",
        "",
        "## Top 20 encoded features",
        "",
        _markdown_table(top_features),
        "",
        "Category one-hot features are separate encoded columns. Month-of-year sine/cosine features represent known calendar seasonality. See the CSV for the complete ordered importance table.",
        "",
    ]
    importance_report_path.write_text("\n".join(importance_markdown), encoding="utf-8")

    evaluation_markdown = [
        "# Gradient Boosting Experiment Report",
        "",
        "## Scope",
        "",
        "This is an alternative model experiment for next-month category-level report counts only. It does not predict recalls, confirm product defects, or measure product safety.",
        "",
        "## Data and evaluation protocol",
        "",
        "- Input: `data/processed/category_month_features.csv`.",
        f"- Exact existing chronological split reused: train {split_info['train_month_range'][0]}–{split_info['train_month_range'][1]} ({split_info['train_rows']:,} rows); validation {split_info['validation_month_range'][0]}–{split_info['validation_month_range'][1]} ({split_info['validation_rows']:,} rows); test {split_info['test_month_range'][0]}–{split_info['test_month_range'][1]} ({split_info['test_rows']:,} rows).",
        "- Missing-history rows were excluded by the existing split helper, with no imputation. All categories share each time boundary; no random split was used.",
        "- Preprocessing matches the existing Random Forest design: training-fitted one-hot encoding for category, numeric lag/count features, and month-of-year sine/cosine values. Target values and target month were not model inputs.",
        "- Gradient Boosting candidates were selected using validation MAE only. The selected model was then refit on train+validation and evaluated on the unchanged test period once.",
        f"- Selected Gradient Boosting parameters: `{parameters}`.",
        f"- Existing Random Forest artifact was loaded from `{rf_model_path}` and not modified. Its test predictions and baseline metrics were recomputed on these same {split_info['test_rows']:,} test rows; saved Random Forest metric values were checked against recomputed values.",
        "",
        "## Held-out test comparison",
        "",
        "All rows below use the same test observations. MAE and RMSE are in report-count units; R² can be negative.",
        "",
        _markdown_table(comparison_sorted),
        "",
        rf_comparison,
        " " + baseline_comparison,
        "",
        f"![Actual versus predicted](figures/gradient_boosting_actual_vs_predicted.png)",
        "",
        f"![Residual analysis](figures/gradient_boosting_residual_analysis.png)",
        "",
        "## Validation tuning",
        "",
        "The candidate configuration was selected solely by validation MAE; validation RMSE/R² and test metrics did not select hyperparameters.",
        "",
        _markdown_table(tuning.sort_values("validation_mae")),
        "",
        "## Feature importance",
        "",
        f"See [Gradient Boosting feature importance report](gradient_boosting_feature_importance.md) and [full feature importance CSV](gradient_boosting_feature_importance.csv). The plot shows only the top encoded features.",
        "",
        f"![Feature importance](figures/gradient_boosting_feature_importance.png)",
        "",
        "## Limitations",
        "",
        "- The category-month observations are only 15 category series and are temporally dependent; the test set is one historical period, not repeated prospective validation.",
        "- The target is a count in a retrospective export. Publication Date was used as an upstream feature-availability proxy, but the export cannot establish exactly what was historically visible or unchanged.",
        "- Complaint totals are report counts, not defect or exposure rates. This experiment provides no recall or safety prediction.",
        "",
        "## Files",
        "",
        f"- Model: `{gb_model_path}`.",
        "- Comparison: `reports/gradient_boosting_comparison.csv`.",
        "- Validation grid: `reports/gradient_boosting_validation_tuning.csv`.",
        "- Feature importance: `reports/gradient_boosting_feature_importance.csv` and `.md`.",
        "",
        "Run `python -m src.gradient_boosting`. Existing outputs are protected; use `--overwrite` only to replace these Gradient Boosting outputs. The existing Random Forest model and reports are never overwritten by this command.",
        "",
    ]
    report_path.write_text("\n".join(evaluation_markdown), encoding="utf-8")


def run_gradient_boosting(
    *,
    input_path: Path = DEFAULT_INPUT,
    random_forest_model_path: Path = RANDOM_FOREST_MODEL,
    random_forest_metrics_path: Path = RANDOM_FOREST_METRICS,
    model_path: Path = DEFAULT_MODEL,
    reports_dir: Path = DEFAULT_REPORTS,
    figures_dir: Path = DEFAULT_FIGURES,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Tune on validation, refit on train+validation, and compare on fixed test."""
    input_path = Path(input_path)
    random_forest_model_path = Path(random_forest_model_path)
    random_forest_metrics_path = Path(random_forest_metrics_path)
    model_path = Path(model_path)
    reports_dir = Path(reports_dir)
    figures_dir = Path(figures_dir)
    comparison_path = reports_dir / "gradient_boosting_comparison.csv"
    tuning_path = reports_dir / "gradient_boosting_validation_tuning.csv"
    importance_path = reports_dir / "gradient_boosting_feature_importance.csv"
    importance_report_path = reports_dir / "gradient_boosting_feature_importance.md"
    report_path = reports_dir / "gradient_boosting_evaluation_report.md"
    actual_plot = figures_dir / "gradient_boosting_actual_vs_predicted.png"
    residual_plot = figures_dir / "gradient_boosting_residual_analysis.png"
    importance_plot = figures_dir / "gradient_boosting_feature_importance.png"
    outputs = (
        model_path,
        comparison_path,
        tuning_path,
        importance_path,
        importance_report_path,
        report_path,
        actual_plot,
        residual_plot,
        importance_plot,
    )
    existing = [path for path in outputs if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "Refusing to overwrite Gradient Boosting outputs; pass --overwrite: "
            + ", ".join(str(path) for path in existing)
        )
    if not random_forest_model_path.is_file():
        raise FileNotFoundError(
            f"Existing Random Forest model not found: {random_forest_model_path}"
        )
    if not random_forest_metrics_path.is_file():
        raise FileNotFoundError(
            f"Existing Random Forest evaluation not found: {random_forest_metrics_path}"
        )

    frame = load_category_features(input_path)
    train, validation, test, split_info = chronological_month_splits(frame)
    train_x, validation_x, test_x = map(_design_matrix, (train, validation, test))
    train_y, validation_y, test_y = train[TARGET], validation[TARGET], test[TARGET]

    best_model: Pipeline | None = None
    best_parameters: dict[str, Any] | None = None
    best_mae = float("inf")
    tuning_rows = []
    for parameters in _validation_grid():
        candidate = _pipeline(**parameters)
        candidate.fit(train_x, train_y)
        validation_prediction = candidate.predict(validation_x)
        mae = float(mean_absolute_error(validation_y, validation_prediction))
        tuning_rows.append({**parameters, "validation_mae": mae})
        LOGGER.info(
            "Gradient Boosting validation MAE %.4f for %s",
            mae,
            parameters,
        )
        if mae < best_mae:
            best_mae = mae
            best_model = candidate
            best_parameters = parameters
    if best_model is None or best_parameters is None:
        raise RuntimeError("Gradient Boosting validation tuning produced no model.")

    train_validation = pd.concat([train, validation], ignore_index=True)
    final_model = _pipeline(**best_parameters)
    final_model.fit(_design_matrix(train_validation), train_validation[TARGET])
    gb_prediction = final_model.predict(test_x)

    rf_model = load(random_forest_model_path)
    rf_prediction = rf_model.predict(test_x)
    rf_metrics = pd.read_csv(random_forest_metrics_path)
    saved_test_metrics = rf_metrics.loc[
        rf_metrics["split"].eq("test")
        & rf_metrics["model"].eq("random_forest")
    ]
    if len(saved_test_metrics) != 1:
        raise ValueError(
            "Existing regression evaluation must contain exactly one Random Forest test row."
        )
    saved_test_metrics = saved_test_metrics.iloc[0]
    if int(saved_test_metrics["n_rows"]) != len(test):
        raise ValueError(
            "Existing Random Forest metric row count does not match the fixed test split."
        )
    recomputed_rf_metrics = _regression_metrics(test_y, rf_prediction)
    for metric, value in recomputed_rf_metrics.items():
        if not np.isclose(
            value, float(saved_test_metrics[metric]), rtol=1e-8, atol=1e-8
        ):
            raise ValueError(
                f"Loaded Random Forest {metric} does not match saved test metrics; "
                "confirm the correct model and feature dataset are being used."
            )

    prediction_map: dict[str, np.ndarray] = {
        "gradient_boosting": gb_prediction,
        "random_forest": rf_prediction,
        "previous_3_month_average": (
            test[BASELINES["previous_3_month_average"]].to_numpy(dtype="float64") / 3
        ),
        "previous_6_month_average": (
            test[BASELINES["previous_6_month_average"]].to_numpy(dtype="float64") / 6
        ),
        "previous_12_month_average": (
            test[BASELINES["previous_12_month_average"]].to_numpy(dtype="float64") / 12
        ),
    }
    comparison_rows = []
    for model_name in MODEL_NAMES:
        metrics = _regression_metrics(test_y, prediction_map[model_name])
        comparison_rows.append(
            {
                "model": model_name,
                "test_rows": len(test),
                "test_feature_month_start": split_info["test_month_range"][0],
                "test_feature_month_end": split_info["test_month_range"][1],
                "mae": metrics["mae"],
                "rmse": metrics["rmse"],
                "r2": metrics["r2"],
            }
        )
    comparison = pd.DataFrame(comparison_rows)
    tuning = pd.DataFrame(tuning_rows).sort_values("validation_mae")
    importance = _feature_importance(final_model)

    for directory in (model_path.parent, reports_dir, figures_dir):
        directory.mkdir(parents=True, exist_ok=True)
    dump(final_model, model_path)
    comparison.to_csv(comparison_path, index=False)
    tuning.to_csv(tuning_path, index=False)
    importance.to_csv(importance_path, index=False)
    _plot_actual_vs_predicted(test_y, gb_prediction, rf_prediction, actual_plot)
    _plot_residuals(test_y, gb_prediction, rf_prediction, residual_plot)
    _plot_importance(importance, importance_plot)
    _write_reports(
        report_path=report_path,
        importance_report_path=importance_report_path,
        comparison=comparison,
        tuning=tuning,
        importance=importance,
        split_info=split_info,
        parameters=best_parameters,
        gb_model_path=model_path,
        rf_model_path=random_forest_model_path,
    )
    return {
        "split": split_info,
        "best_parameters": best_parameters,
        "validation_tuning": tuning,
        "comparison": comparison,
        "feature_importance": importance,
        "model_path": str(model_path),
        "comparison_path": str(comparison_path),
        "report_path": str(report_path),
        "importance_report_path": str(importance_report_path),
        "plots": [str(actual_plot), str(residual_plot), str(importance_plot)],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--random-forest-model", type=Path, default=RANDOM_FOREST_MODEL)
    parser.add_argument(
        "--random-forest-metrics", type=Path, default=RANDOM_FOREST_METRICS
    )
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS)
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace only Gradient Boosting outputs; never changes Random Forest files.",
    )
    arguments = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        result = run_gradient_boosting(
            input_path=arguments.input,
            random_forest_model_path=arguments.random_forest_model,
            random_forest_metrics_path=arguments.random_forest_metrics,
            model_path=arguments.model,
            reports_dir=arguments.reports_dir,
            figures_dir=arguments.figures_dir,
            overwrite=arguments.overwrite,
        )
    except (
        FileNotFoundError,
        FileExistsError,
        RuntimeError,
        ValueError,
        OSError,
        EOFError,
    ) as error:
        LOGGER.error("%s", error)
        return 1
    LOGGER.info(
        "Gradient Boosting report written to %s",
        result["report_path"],
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
