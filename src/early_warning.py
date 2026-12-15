"""Flag unusual category complaint-report counts with a simple rolling threshold."""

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

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CLEANED_INPUT = PROJECT_ROOT / "data" / "processed" / "cleaned_incidents.csv"
DEFAULT_CATEGORY_FEATURES = (
    PROJECT_ROOT / "data" / "processed" / "category_month_features.csv"
)
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "processed" / "early_warning_results.csv"
DEFAULT_REPORT = PROJECT_ROOT / "reports" / "early_warning_report.md"
DEFAULT_FIGURES = PROJECT_ROOT / "reports" / "figures"
LOGGER = logging.getLogger(__name__)

CATEGORY = "product_category"
REPORT_DATE = "report_date"
PUBLICATION_DATE = "publication_date"
REPORT_MONTH = "report_month"
WINDOW_MONTHS = 6
THRESHOLD_MULTIPLIER = 2.0
FIGURE_NAMES = (
    "early_warning_monthly_counts.png",
    "early_warning_alert_summary.png",
)


def load_inputs(
    cleaned_path: Path = DEFAULT_CLEANED_INPUT,
    category_features_path: Path = DEFAULT_CATEGORY_FEATURES,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the incident date/category fields and category-feature cross-check."""
    for path in (cleaned_path, category_features_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required early-warning input not found: {path}")
    try:
        incidents = pd.read_csv(
            cleaned_path,
            usecols=[CATEGORY, REPORT_DATE, PUBLICATION_DATE],
            low_memory=False,
        )
        category_features = pd.read_csv(
            category_features_path,
            usecols=[
                CATEGORY,
                "feature_month",
                "current_month_complaint_count_available",
                "complaint_count_previous_6_months",
            ],
            low_memory=False,
        )
    except (OSError, UnicodeError, pd.errors.ParserError, ValueError) as error:
        raise RuntimeError(f"Could not read early-warning inputs: {error}") from error

    required_incident_missing = incidents[[CATEGORY, REPORT_DATE]].isna().to_numpy().any()
    if required_incident_missing:
        raise ValueError(
            "Cleaned incidents contain missing category or Report Date values; "
            "review preprocessing before generating alerts."
        )
    incidents[REPORT_DATE] = pd.to_datetime(incidents[REPORT_DATE], errors="coerce")
    incidents[PUBLICATION_DATE] = pd.to_datetime(
        incidents[PUBLICATION_DATE], errors="coerce"
    )
    if incidents[REPORT_DATE].isna().any():
        raise ValueError("Some nonmissing Report Date values could not be parsed.")
    if incidents[PUBLICATION_DATE].isna().any():
        raise ValueError(
            "Publication Date is required for cutoff-aware early-warning counts."
        )
    incidents[REPORT_MONTH] = incidents[REPORT_DATE].dt.to_period("M")
    category_features["feature_month"] = pd.PeriodIndex(
        category_features["feature_month"], freq="M"
    )
    if category_features.duplicated([CATEGORY, "feature_month"]).any():
        raise ValueError("Duplicate category-month rows in category_month_features.csv.")
    return incidents, category_features


def _previous_months(month: pd.Period, window: int = WINDOW_MONTHS) -> list[pd.Period]:
    """Return the chronological calendar months before (not including) month."""
    if window < 1:
        raise ValueError("Historical window must be at least one month.")
    return [month - offset for offset in range(window, 0, -1)]


def _history_statistics(
    history_counts: pd.Series,
    *,
    required_months: int = WINDOW_MONTHS,
) -> tuple[int, float, float, float]:
    """Calculate mean, sample standard deviation, and threshold only for full history."""
    known = history_counts.dropna()
    observed_months = int(known.size)
    if len(history_counts) != required_months or observed_months < required_months:
        return observed_months, np.nan, np.nan, np.nan
    average = float(known.mean())
    standard_deviation = float(known.std(ddof=1))
    threshold = average + THRESHOLD_MULTIPLIER * standard_deviation
    return observed_months, average, standard_deviation, threshold


def _is_complete_calendar_month(
    month: pd.Period,
    *,
    first_month: pd.Period,
    latest_month: pd.Period,
    earliest_date: pd.Timestamp,
    latest_date: pd.Timestamp,
) -> bool:
    """Treat only observed interior months and complete boundary months as complete."""
    starts_after_observation = month != first_month or (
        earliest_date.normalize() == first_month.start_time.normalize()
    )
    ends_before_observation = month != latest_month or (
        latest_date.normalize() == latest_month.end_time.normalize()
    )
    return starts_after_observation and ends_before_observation


def _monthly_results(
    incidents: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build as-of monthly counts and alerts without filling missing category-months."""
    categories = sorted(incidents[CATEGORY].astype("string").unique().tolist())
    all_months = pd.period_range(
        incidents[REPORT_MONTH].min(),
        incidents[REPORT_MONTH].max(),
        freq="M",
    )
    if len(all_months) <= WINDOW_MONTHS:
        raise ValueError("Not enough calendar months for a six-month history.")
    first_month, latest_month = all_months[0], all_months[-1]
    earliest_date = incidents[REPORT_DATE].min()
    latest_date = incidents[REPORT_DATE].max()

    # Keep report-date month, publication month, and category distinct until
    # each calendar cutoff is evaluated.
    cohorts = (
        incidents.assign(
            publication_month=incidents[PUBLICATION_DATE].dt.to_period("M")
        )
        .groupby(
            [CATEGORY, REPORT_MONTH, "publication_month"],
            sort=False,
            observed=True,
        )
        .size()
        .rename("report_count")
        .reset_index()
    )

    rows: list[dict[str, Any]] = []
    cross_check_counts = {
        "current_month_checks": 0,
        "current_month_mismatches": 0,
        "previous_6_month_checks": 0,
        "previous_6_month_mismatches": 0,
    }

    for month in all_months:
        # A month's reports are considered available only when their Publication
        # Date is on or before that month's end; this is a historical proxy.
        available = cohorts.loc[
            (cohorts["publication_month"] <= month)
            & (cohorts[REPORT_MONTH] <= month)
        ]
        month_counts = (
            available.groupby([CATEGORY, REPORT_MONTH], sort=False)["report_count"]
            .sum()
        )
        history_months = _previous_months(month)
        month_is_complete = _is_complete_calendar_month(
            month,
            first_month=first_month,
            latest_month=latest_month,
            earliest_date=earliest_date,
            latest_date=latest_date,
        )

        for category in categories:
            current_key = (category, month)
            current_count = month_counts.get(current_key, np.nan)
            history = pd.Series(
                [
                    (
                        month_counts.get((category, history_month), np.nan)
                        if _is_complete_calendar_month(
                            history_month,
                            first_month=first_month,
                            latest_month=latest_month,
                            earliest_date=earliest_date,
                            latest_date=latest_date,
                        )
                        else np.nan
                    )
                    for history_month in history_months
                ],
                index=history_months,
                dtype="float64",
            )
            observed_history, historical_mean, historical_std, threshold = (
                _history_statistics(history)
            )
            reports_in_current_month = pd.notna(current_count)
            history_months_without_usable_counts = WINDOW_MONTHS - observed_history

            if not month_is_complete:
                alert_level = "Not evaluated"
                assessment_status = "incomplete_boundary_month"
                alert_reason = (
                    "The first or latest month is incomplete at the observed date boundary."
                )
                threshold_crossed: Any = pd.NA
            elif observed_history < WINDOW_MONTHS:
                alert_level = "Insufficient history"
                assessment_status = "insufficient_history"
                alert_reason = (
                    f"Only {observed_history} of {WINDOW_MONTHS} previous complete "
                    "category-months had matching reports available by this cutoff."
                )
                threshold_crossed = pd.NA
            elif not reports_in_current_month:
                alert_level = "Not evaluated"
                assessment_status = "no_reports_available_by_cutoff"
                alert_reason = (
                    "No matching reports had been published by this month-end cutoff; "
                    "this is not evidence that no real-world incidents occurred."
                )
                threshold_crossed = pd.NA
            elif float(current_count) > threshold:
                alert_level = "Investigation alert"
                assessment_status = "investigation_alert"
                alert_reason = "Current available report count exceeds the historical threshold."
                threshold_crossed = True
            else:
                alert_level = "Normal"
                assessment_status = "evaluated_below_threshold"
                alert_reason = "Current available report count is at or below the threshold."
                threshold_crossed = False

            rows.append(
                {
                    CATEGORY: category,
                    "month": str(month),
                    "monthly_report_count": (
                        int(current_count) if reports_in_current_month else pd.NA
                    ),
                    "report_observation_status": (
                        "reports_available_by_cutoff"
                        if reports_in_current_month
                        else "no_reports_available_by_cutoff"
                    ),
                    "is_complete_month": bool(month_is_complete),
                    "historical_months_required": WINDOW_MONTHS,
                    "historical_months_with_reports": observed_history,
                    "historical_months_without_usable_counts": (
                        history_months_without_usable_counts
                    ),
                    "historical_6_month_average": historical_mean,
                    "historical_6_month_std": historical_std,
                    "investigation_threshold": threshold,
                    "threshold_multiplier": THRESHOLD_MULTIPLIER,
                    "threshold_crossed": threshold_crossed,
                    "alert_level": alert_level,
                    "assessment_status": assessment_status,
                    "assessment_reason": alert_reason,
                }
            )

    results = pd.DataFrame(rows)
    metrics = {
        "input_records": len(incidents),
        "category_count": len(categories),
        "month_count": len(all_months),
        "first_month": str(first_month),
        "latest_month": str(latest_month),
        "earliest_report_date": earliest_date.date().isoformat(),
        "latest_report_date": latest_date.date().isoformat(),
        "earliest_report_date_day": int(earliest_date.day),
        "latest_report_date_day": int(latest_date.day),
        "first_month_complete": _is_complete_calendar_month(
            first_month,
            first_month=first_month,
            latest_month=latest_month,
            earliest_date=earliest_date,
            latest_date=latest_date,
        ),
        "latest_month_complete": _is_complete_calendar_month(
            latest_month,
            first_month=first_month,
            latest_month=latest_month,
            earliest_date=earliest_date,
            latest_date=latest_date,
        ),
        "category_month_rows": len(results),
        "no_reports_available_by_cutoff_months": int(
            results["report_observation_status"]
            .eq("no_reports_available_by_cutoff")
            .sum()
        ),
        "alert_counts": results["alert_level"].value_counts().to_dict(),
        "status_counts": results["assessment_status"].value_counts().to_dict(),
        **cross_check_counts,
    }
    return results, metrics


def _cross_check_category_features(
    incidents: pd.DataFrame,
    category_features: pd.DataFrame,
) -> dict[str, int]:
    """Confirm observed counts align with the existing availability-aware panel."""
    categories = set(incidents[CATEGORY].astype("string").unique())
    if set(category_features[CATEGORY].astype("string").unique()) != categories:
        raise ValueError(
            "Category values differ between cleaned incidents and category_month_features.csv."
        )
    cohorts = (
        incidents.assign(
            publication_month=incidents[PUBLICATION_DATE].dt.to_period("M")
        )
        .groupby(
            [CATEGORY, REPORT_MONTH, "publication_month"],
            sort=False,
            observed=True,
        )
        .size()
        .rename("report_count")
        .reset_index()
    )
    checks = {
        "current_month_checks": 0,
        "current_month_mismatches": 0,
        "previous_6_month_checks": 0,
        "previous_6_month_mismatches": 0,
    }
    for row in category_features.itertuples(index=False):
        month = row.feature_month
        available = cohorts.loc[
            (cohorts["publication_month"] <= month)
            & (cohorts[REPORT_MONTH] <= month)
        ]
        monthly_counts = (
            available.groupby([CATEGORY, REPORT_MONTH], sort=False)["report_count"]
            .sum()
        )
        current = int(monthly_counts.get((row.product_category, month), 0))
        if pd.notna(row.current_month_complaint_count_available):
            checks["current_month_checks"] += 1
            checks["current_month_mismatches"] += int(
                current != int(row.current_month_complaint_count_available)
            )
        if pd.notna(row.complaint_count_previous_6_months):
            history_months = _previous_months(month)
            previous = sum(
                int(monthly_counts.get((row.product_category, history_month), 0))
                for history_month in history_months
            )
            checks["previous_6_month_checks"] += 1
            checks["previous_6_month_mismatches"] += int(
                previous != int(row.complaint_count_previous_6_months)
            )
    if checks["current_month_mismatches"] or checks["previous_6_month_mismatches"]:
        raise ValueError(
            "Report Date/Publication Date counts do not match the existing "
            f"category-month panel: {checks}"
        )
    return checks


def _markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "_No rows._"
    values = frame.copy()
    for column in values.select_dtypes(include="number").columns:
        values[column] = values[column].map(
            lambda value: (
                f"{value:,.0f}"
                if pd.notna(value) and float(value).is_integer()
                else (f"{value:.3f}" if pd.notna(value) else "NA")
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


def _plot_monthly_counts(results: pd.DataFrame, path: Path) -> None:
    """Show the five most-reported categories with alert months marked."""
    totals = (
        results.groupby(CATEGORY)["monthly_report_count"]
        .sum(min_count=1)
        .sort_values(ascending=False)
    )
    top_categories = list(totals.head(5).index)
    for category in results.loc[
        results["alert_level"].eq("Investigation alert"), CATEGORY
    ].unique():
        if category not in top_categories:
            top_categories.append(category)
    figure, axis = plt.subplots(figsize=(13, 6))
    colors = plt.get_cmap("tab10").colors
    for color, category in zip(colors, top_categories):
        subset = results.loc[results[CATEGORY].eq(category)].copy()
        dates = pd.PeriodIndex(subset["month"], freq="M").to_timestamp()
        counts = pd.to_numeric(subset["monthly_report_count"], errors="coerce")
        axis.plot(dates, counts, label=category, color=color, linewidth=1.2)
        alerts = subset["alert_level"].eq("Investigation alert")
        if alerts.any():
            axis.scatter(
                dates[alerts],
                counts[alerts],
                color="red",
                marker="x",
                s=45,
                linewidths=1.5,
                zorder=5,
            )
    axis.set_title(
        "Monthly category report counts (red × marks investigation alerts)"
    )
    axis.set_xlabel("Report Date month")
    axis.set_ylabel("Reports available in snapshot by that month's end")
    axis.legend(loc="upper left", ncol=2)
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def _plot_alert_summary(results: pd.DataFrame, path: Path) -> None:
    categories = sorted(results[CATEGORY].unique())
    counts = (
        results.loc[results["alert_level"].eq("Investigation alert")]
        .groupby(CATEGORY)
        .size()
        .reindex(categories, fill_value=0)
        .sort_values()
    )
    figure, axis = plt.subplots(figsize=(10, 6))
    axis.barh(counts.index, counts.values, color="#C00000")
    axis.set_title("Investigation alerts by category (historical periods)")
    axis.set_xlabel("Number of threshold crossings")
    axis.grid(axis="x", alpha=0.25)
    figure.tight_layout()
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def _write_report(
    path: Path,
    results: pd.DataFrame,
    metrics: dict[str, Any],
    input_checks: dict[str, int],
) -> None:
    alerts = (
        results.loc[results["alert_level"].eq("Investigation alert")]
        .groupby(CATEGORY)
        .size()
        .sort_values(ascending=False)
        .rename("investigation_alerts")
        .reset_index()
    )
    latest_rows = results.loc[
        results["month"].eq(metrics["latest_month"]),
        [
            CATEGORY,
            "monthly_report_count",
            "investigation_threshold",
            "alert_level",
            "assessment_status",
        ],
    ]
    alert_details = results.loc[
        results["alert_level"].eq("Investigation alert"),
        [
            CATEGORY,
            "month",
            "monthly_report_count",
            "historical_6_month_average",
            "historical_6_month_std",
            "investigation_threshold",
        ],
    ]
    alert_count = int(metrics["alert_counts"].get("Investigation alert", 0))
    normal_count = int(metrics["alert_counts"].get("Normal", 0))
    insufficient = int(metrics["alert_counts"].get("Insufficient history", 0))
    not_evaluated = int(metrics["alert_counts"].get("Not evaluated", 0))
    text = [
        "# Simple Category Early-Warning Report",
        "",
        "## Purpose",
        "",
        "This exploratory mechanism flags category-months whose publicly recorded complaint-report count is unusually high relative to that category's recent history. It is an investigation prompt only; it does not identify confirmed defects, unsafe products, or recalls.",
        "",
        "## Data inspected",
        "",
        f"- Cleaned incident rows: **{metrics['input_records']:,}** across **{metrics['category_count']}** categories.",
        f"- Report Date range: **{metrics['earliest_report_date']} to {metrics['latest_report_date']}** ({metrics['month_count']} calendar months).",
        f"- Latest month in the snapshot: **{metrics['latest_month']}**. It is {'complete at the observed date boundary' if metrics['latest_month_complete'] else 'incomplete because the latest Report Date is before month end'}; alerts for it are not evaluated.",
        f"- The first month, **{metrics['first_month']}**, is {'complete at the observed date boundary' if metrics['first_month_complete'] else 'partial because the earliest Report Date is after month start'}. Partial boundary months do not provide full historical observations.",
        f"- Built **{metrics['category_month_rows']:,}** category-month rows. **{metrics['no_reports_available_by_cutoff_months']:,}** category-months had no matching reports published by that month's cutoff and remain missing (not set to zero).",
        f"- Existing `category_month_features.csv` cross-check: {input_checks['current_month_checks']:,} current-month values checked, {input_checks['current_month_mismatches']:,} mismatches; {input_checks['previous_6_month_checks']:,} prior-six-month sums checked, {input_checks['previous_6_month_mismatches']:,} mismatches.",
        "",
        "## How the threshold works",
        "",
        "For a category and month, the mechanism calculates:",
        "",
        "```text",
        "threshold = average(report counts in the previous 6 calendar months)",
        "          + 2 × standard deviation(of those 6 monthly counts)",
        "```",
        "",
        "The standard deviation uses the sample estimate (`ddof=1`).",
        "",
        "- Only months before the month being evaluated are used. The current month is never included in its own average or standard deviation.",
        "- The implementation requires six preceding complete calendar months with observed category counts. If one or more months have no matching reports available by the evaluated month's cutoff, that history window is insufficient rather than filling the missing month with zero.",
        "- Partial first/latest boundary months are not counted as complete historical observations.",
        "- Monthly counts are calculated from Report Date, while Publication Date is used as an as-of cutoff: only reports published on or before the evaluated month's end can contribute. This reduces future-publication leakage, but the retrospective snapshot cannot prove exactly what was historically visible or whether records were later edited.",
        "- `Investigation alert` means the current available report count is strictly greater than the threshold. `Normal` means it is at or below the threshold. Incomplete months, months with no matching current reports available by the cutoff, and windows with insufficient history are not called normal.",
        "- The boundary months are flagged incomplete based on the earliest/latest observed Report Dates. Calendar completeness between those boundaries cannot be independently verified from this export.",
        "",
        "## Results",
        "",
        f"- Historical threshold crossings: **{alert_count:,}** category-months.",
        f"- `Normal`: **{normal_count:,}** evaluated category-months.",
        f"- `Insufficient history`: **{insufficient:,}** category-months.",
        f"- `Not evaluated` (boundary month or no matching current-month reports): **{not_evaluated:,}** category-months.",
        "- A category-month with no matching report rows available by its cutoff is left missing and labeled `no_reports_available_by_cutoff`; a later publication may add reports to that Report Date month. It is not interpreted as zero real-world incidents.",
        "",
        "Investigation alerts by category:",
        "",
        _markdown_table(alerts),
        "",
        "Alert details:",
        "",
        _markdown_table(alert_details),
        "",
        "Latest month status:",
        "",
        _markdown_table(latest_rows),
        "",
        "![Monthly counts and alerts](figures/early_warning_monthly_counts.png)",
        "",
        "![Historical alert counts by category](figures/early_warning_alert_summary.png)",
        "",
        "## Interpretation and limitations",
        "",
        "- An alert says only that the number of reports visible in this export crossed a simple historical threshold. It is a reason for human review, not a statistical guarantee.",
        "- Public reports are self-selected and are not adjusted for product sales, exposure, or changing submission/publication practices.",
        "- Injury values, fire keywords, and overheating keywords are not used to trigger these category-level alerts. This mechanism only compares report counts.",
        "- No complaint report proves a product is defective, and the mechanism does not predict recalls.",
        "- Because the input is a retrospective snapshot, publication dates are an availability proxy, not a version history. Historical alerts should not be presented as if they were real-time alerts generated at the time.",
        "",
        "## Outputs",
        "",
        "- Results: `data/processed/early_warning_results.csv`.",
        "- Figures: `reports/figures/early_warning_monthly_counts.png` and `reports/figures/early_warning_alert_summary.png`.",
        "- Re-run from the project root with `python -m src.early_warning`. Existing outputs are protected unless `--overwrite` is explicitly supplied; that flag replaces only this step's CSV, report, and figures.",
        "",
    ]
    path.write_text("\n".join(text), encoding="utf-8")


def run_early_warning(
    *,
    cleaned_path: Path = DEFAULT_CLEANED_INPUT,
    category_features_path: Path = DEFAULT_CATEGORY_FEATURES,
    output_path: Path = DEFAULT_OUTPUT,
    report_path: Path = DEFAULT_REPORT,
    figures_dir: Path = DEFAULT_FIGURES,
    overwrite: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run cutoff-aware threshold analysis and save new results and figures."""
    output_path, report_path, figures_dir = map(
        Path, (output_path, report_path, figures_dir)
    )
    figure_paths = [figures_dir / name for name in FIGURE_NAMES]
    outputs = [output_path, report_path, *figure_paths]
    existing = [path for path in outputs if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "Refusing to overwrite early-warning outputs: "
            + ", ".join(str(path) for path in existing)
        )

    incidents, category_features = load_inputs(cleaned_path, category_features_path)
    input_checks = _cross_check_category_features(incidents, category_features)
    results, metrics = _monthly_results(incidents)
    metrics["alert_counts"] = results["alert_level"].value_counts().to_dict()
    metrics["status_counts"] = results["assessment_status"].value_counts().to_dict()
    metrics.update(input_checks)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_path, index=False)
    _plot_monthly_counts(results, figure_paths[0])
    _plot_alert_summary(results, figure_paths[1])
    _write_report(report_path, results, metrics, input_checks)
    LOGGER.info(
        "Early-warning run complete: %s investigation alerts across %s category-months.",
        f"{metrics['alert_counts'].get('Investigation alert', 0):,}",
        f"{len(results):,}",
    )
    LOGGER.info("Results saved to %s", output_path)
    LOGGER.info("Report saved to %s", report_path)
    return results, metrics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cleaned-input", type=Path, default=DEFAULT_CLEANED_INPUT)
    parser.add_argument(
        "--category-features", type=Path, default=DEFAULT_CATEGORY_FEATURES
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Regenerate only the early-warning CSV, report, and figures.",
    )
    arguments = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        run_early_warning(
            cleaned_path=arguments.cleaned_input,
            category_features_path=arguments.category_features,
            output_path=arguments.output,
            report_path=arguments.report,
            figures_dir=arguments.figures_dir,
            overwrite=arguments.overwrite,
        )
    except (
        FileNotFoundError,
        FileExistsError,
        RuntimeError,
        ValueError,
        OSError,
    ) as error:
        LOGGER.error("%s", error)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
