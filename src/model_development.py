"""Run the category forecasting and product-pattern clustering experiments."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from src.clustering import run_clustering
from src.regression import run_regression

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPORT = PROJECT_ROOT / "reports" / "model_development_report.md"
LOGGER = logging.getLogger(__name__)


def _markdown_table(frame: pd.DataFrame, *, digits: int = 3) -> str:
    if frame.empty:
        return "_No results._"
    values = frame.copy()
    for column in values.select_dtypes(include="number").columns:
        values[column] = values[column].map(
            lambda value: (
                f"{value:,.0f}"
                if pd.notna(value) and float(value).is_integer()
                else (f"{value:,.{digits}f}" if pd.notna(value) else "NA")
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


def _write_report(
    report_path: Path,
    regression: dict[str, Any],
    clustering: dict[str, Any],
) -> None:
    split = regression["split"]
    metrics = pd.DataFrame(regression["metrics"])
    test_metrics = metrics.loc[metrics["split"].eq("test")].sort_values("mae")
    validation_metrics = metrics.loc[metrics["split"].eq("validation")].sort_values("mae")
    candidates = pd.DataFrame(regression["validation_candidates"])
    cluster_diagnostics = pd.DataFrame(clustering["k_values"])
    profiles = pd.DataFrame(clustering["profiles"])
    best_silhouette_k = int(
        cluster_diagnostics.loc[
            cluster_diagnostics["silhouette_sampled"].idxmax(), "k"
        ]
    )
    best_calinski_k = int(
        cluster_diagnostics.loc[
            cluster_diagnostics["calinski_harabasz"].idxmax(), "k"
        ]
    )
    best_davies_k = int(
        cluster_diagnostics.loc[
            cluster_diagnostics["davies_bouldin"].idxmin(), "k"
        ]
    )
    profile_descriptions = [
        (
            f"- Cluster {int(row.cluster)} contains {int(row.candidate_group_count):,} "
            f"candidate groups; mean total reports={row.total_complaint_count_mean:.2f}, "
            f"mean monthly count={row.average_monthly_complaint_count_mean:.3f}, "
            f"mean monthly standard deviation={row.monthly_complaint_count_std_mean:.3f}, "
            f"injury proportion={row.injury_report_proportion_known_mean:.3f}, "
            f"fire-keyword proportion={row.fire_related_report_proportion_mean:.3f}, "
            f"overheating-keyword proportion={row.overheating_related_report_proportion_mean:.3f}."
        )
        for row in profiles.itertuples()
    ]
    profile_display = profiles[
        [
            "cluster",
            "candidate_group_count",
            "total_complaint_count_mean",
            "average_monthly_complaint_count_mean",
            "monthly_complaint_count_std_mean",
            "injury_report_proportion_known_mean",
            "fire_related_report_proportion_mean",
            "overheating_related_report_proportion_mean",
        ]
    ].rename(
        columns={
            "candidate_group_count": "groups",
            "total_complaint_count_mean": "mean_total_reports",
            "average_monthly_complaint_count_mean": "mean_monthly_reports",
            "monthly_complaint_count_std_mean": "mean_monthly_std",
            "injury_report_proportion_known_mean": "mean_injury_proportion",
            "fire_related_report_proportion_mean": "mean_fire_keyword_proportion",
            "overheating_related_report_proportion_mean": "mean_overheating_keyword_proportion",
        }
    )
    selected_k = clustering["selected_k"]
    selected_profile = profiles.loc[profiles["cluster"].eq(selected_k)]
    best_test = test_metrics.iloc[0] if not test_metrics.empty else None
    random_forest_test = metrics.loc[
        metrics["split"].eq("test") & metrics["model"].eq("random_forest")
    ]
    rf_mae = float(random_forest_test.iloc[0]["mae"]) if not random_forest_test.empty else float("nan")
    best_baseline = test_metrics.loc[
        test_metrics["model"].ne("random_forest")
    ].iloc[0]
    if pd.notna(rf_mae) and rf_mae < float(best_baseline["mae"]):
        regression_conclusion = (
            f"On this held-out period, Random Forest MAE ({rf_mae:.3f}) was below "
            f"the best tested simple baseline ({best_baseline['model']}, "
            f"MAE {float(best_baseline['mae']):.3f}). This is a retrospective "
            "exploratory result and does not establish stable forecasting skill."
        )
    else:
        regression_conclusion = (
            f"On this held-out period, Random Forest did not beat the best simple "
            f"baseline ({best_baseline['model']}, MAE "
            f"{float(best_baseline['mae']):.3f}); no forecasting advantage is "
            "demonstrated."
        )

    text = [
        "# Step 4 Model Development Report",
        "",
        "## Scope",
        "",
        "These experiments estimate next-month public report counts and group product-report patterns only. They do not predict recalls, establish defect status, or measure product safety. Complaint counts are not defect rates, and fire/overheating inputs are keyword-derived indicators.",
        "",
        "## Regression: category-month next-month report counts",
        "",
        "- Input: `data/processed/category_month_features.csv`; 15 categories across 187 feature months in the source panel.",
        f"- Usable complete-feature rows: **{split['usable_rows']:,}** of {split['input_rows']:,}; {split['dropped_missing_predictor_or_target_rows']:,} rows were excluded because rolling history was unavailable. No values were imputed.",
        "- Split at shared feature-month boundaries (not random rows):",
        f"  - Train: {split['train_month_range'][0]}–{split['train_month_range'][1]} ({split['train_rows']:,} rows).",
        f"  - Validation: {split['validation_month_range'][0]}–{split['validation_month_range'][1]} ({split['validation_rows']:,} rows).",
        f"  - Test: {split['test_month_range'][0]}–{split['test_month_range'][1]} ({split['test_rows']:,} rows).",
        "- Hyperparameters were selected by validation MAE only. The selected Random Forest was refit on train+validation, then evaluated once on the final test period.",
        "- The model uses numeric lag/count features, one-hot category encoding fit on training data, and month-of-year sine/cosine features. Neither target month nor any target-derived feature is passed as an input.",
        "- Simple baselines: last available feature-month count, and means of the previous 3, 6, and 12 reported months. Baselines use only information available in each feature row.",
        "",
        "### Validation candidate scores",
        "",
        _markdown_table(candidates),
        "",
        f"Selected parameters: `{regression['best_parameters']}`.",
        "",
        "### Metrics",
        "",
        "MAE and RMSE are in report-count units; R² is descriptive and can be negative.",
        "",
        "Validation:",
        "",
        _markdown_table(validation_metrics[["model", "n_rows", "mae", "rmse", "r2"]]),
        "",
        "Held-out test:",
        "",
        _markdown_table(test_metrics[["model", "n_rows", "mae", "rmse", "r2"]]),
        "",
        regression_conclusion,
        "",
        f"![Held-out regression metrics](figures/regression_test_metrics.png)",
        "",
        f"![Held-out monthly total predictions](figures/regression_test_forecasts.png)",
        "",
        "### Forecasting limitations",
        "",
        "- The 15 category series are few and share common reporting trends; category-month rows are not independent observations.",
        "- Report Date counts are based on a retrospective export. Publication Date was used upstream as an availability proxy, but the snapshot cannot prove historical visibility or that records were unchanged at each cutoff.",
        "- The target is next-month Report Date counts found in this export even if those reports were published later. Publication delays and future updates can therefore affect the retrospective target.",
        "- Latest target month is October 2026; November 2026 Report Date coverage is partial. This cannot be treated as a live forecast validation.",
        "- Evaluate category-level predictions as exploratory counts only; no exposure denominator or non-reporting data is available.",
        "",
        "## Clustering: product complaint-pattern groups",
        "",
        f"- `product_clustering_features.csv` contains **{clustering['candidate_groups']:,}** candidate groups. The clustering fit used the **{clustering['clustered_groups']:,}** groups with at least two reports; **{clustering['single_report_groups_excluded_from_fit']:,}** singleton groups were not used to fit K-Means, but remain in the assignment CSV with an explicit exclusion status and blank cluster.",
        "- Inputs are exactly six raw numeric features: total reports, average monthly reports, monthly report-count standard deviation, known-status injury proportion, fire-keyword proportion, and overheating-keyword proportion. Product candidate IDs/manufacturer/model metadata are excluded from the input matrix.",
        "- The three nonnegative count features were transformed with `log1p`; a `StandardScaler` was fit only to the repeated-report groups used by this unsupervised fit. Previously scaled columns in the input CSV were not used.",
        "- Singleton groups were excluded from fitting because a one-report group has no repeated complaint pattern to compare. No records are deleted: their candidate IDs and `excluded_single_report_candidate_group` status are retained in the assignment CSV.",
        "- K was compared from 2 through 10 using sampled silhouette (up to 5,000 actual candidate rows), full-data Calinski–Harabasz and Davies–Bouldin scores, and inertia. K was selected by highest sampled silhouette, breaking exact ties with lower Davies–Bouldin.",
        "",
        "### K diagnostics",
        "",
        _markdown_table(cluster_diagnostics),
        "",
        f"Selected **K={selected_k}**, silhouette={float(clustering['selected_diagnostics']['silhouette_sampled']):.4f}, Davies–Bouldin={float(clustering['selected_diagnostics']['davies_bouldin']):.4f}.",
        f"Diagnostic optima do not fully agree: silhouette favors K={best_silhouette_k}, Calinski–Harabasz favors K={best_calinski_k}, and Davies–Bouldin favors K={best_davies_k}. Treat K={selected_k} as a provisional exploratory choice, not a uniquely validated cluster count.",
        "",
        "### Selected cluster profiles (original feature means)",
        "",
        _markdown_table(profile_display),
        "",
        *profile_descriptions,
        "",
        "Cluster descriptions refer only to complaint/report patterns in this export. The profile means above are the original units/proportions; the color-scaled figure is for visual comparison only.",
        "",
        f"![K-Means diagnostics](figures/kmeans_diagnostics.png)",
        "",
        f"![K-Means original-feature profiles](figures/kmeans_cluster_profiles.png)",
        "",
        "Product manufacturer+model strings are candidate identifiers, not confirmed identities. The initial all-candidate sweep was dominated by single-report groups (41,666 of 43,827) and largely separated their binary injury/keyword profiles; the saved model therefore uses only the explicitly reported repeated-group subset. Even this subset is descriptive and is not evidence of defect, hazard, or recall.",
        "",
        "## Saved artifacts",
        "",
        f"- Regression model: `{regression['model_path']}`.",
        f"- Regression metrics: `{regression['metrics_path']}`.",
        f"- K-Means model plus fitted scaler: `{clustering['model_path']}`.",
        f"- Candidate assignments: `{clustering['assignments_path']}`.",
        f"- K diagnostics: `{clustering['diagnostics_path']}`.",
        f"- Cluster profiles: `{clustering['profiles_path']}`.",
        "",
        "Run `python -m src.model_development` from the project root to reproduce these experiments. Existing model outputs are protected; `--overwrite` is required to regenerate them.",
        "",
    ]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(text), encoding="utf-8")


def run_model_development(
    *,
    overwrite: bool = False,
    report_path: Path = DEFAULT_REPORT,
) -> dict[str, Any]:
    """Run both experiments after checking all deliverable destinations."""
    report_path = Path(report_path)
    expected_outputs = (
        report_path,
        PROJECT_ROOT / "models" / "regression" / "category_random_forest.joblib",
        PROJECT_ROOT / "reports" / "regression_evaluation.csv",
        PROJECT_ROOT / "reports" / "figures" / "regression_test_metrics.png",
        PROJECT_ROOT / "reports" / "figures" / "regression_test_forecasts.png",
        PROJECT_ROOT / "models" / "clustering" / "product_kmeans.joblib",
        PROJECT_ROOT / "data" / "processed" / "product_cluster_assignments.csv",
        PROJECT_ROOT / "reports" / "kmeans_k_diagnostics.csv",
        PROJECT_ROOT / "reports" / "kmeans_cluster_profiles.csv",
        PROJECT_ROOT / "reports" / "figures" / "kmeans_diagnostics.png",
        PROJECT_ROOT / "reports" / "figures" / "kmeans_cluster_profiles.png",
    )
    existing = [path for path in expected_outputs if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "Model-development outputs already exist; pass --overwrite to replace: "
            + ", ".join(str(path) for path in existing)
        )
    regression = run_regression(overwrite=overwrite)
    clustering = run_clustering(overwrite=overwrite)
    _write_report(report_path, regression, clustering)
    return {"regression": regression, "clustering": clustering, "report": str(report_path)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing models, evaluations, plots, assignments, and report.",
    )
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    arguments = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        result = run_model_development(
            overwrite=arguments.overwrite,
            report_path=arguments.report,
        )
    except (FileNotFoundError, FileExistsError, RuntimeError, ValueError, OSError) as error:
        LOGGER.error("%s", error)
        return 1
    LOGGER.info("Model development report written to %s", result["report"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
