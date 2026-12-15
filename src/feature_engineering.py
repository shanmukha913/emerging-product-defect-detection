"""Build retrospective complaint-count features without training models."""

from __future__ import annotations

import argparse
import logging
import sys
import tempfile
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "processed" / "cleaned_incidents.csv"
DEFAULT_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DEFAULT_REPORT = PROJECT_ROOT / "reports" / "feature_engineering_report.md"
DEFAULT_CONTEXT_REPORTS = (
    PROJECT_ROOT / "reports" / "preprocessing_report.md",
    PROJECT_ROOT / "reports" / "eda_report.md",
    PROJECT_ROOT / "reports" / "updated_feasibility_report.md",
)
LOGGER = logging.getLogger(__name__)

PRODUCT_KEY = "product_key_candidate"
IDENTIFIER_STATUS = "product_identifier_status"
CATEGORY = "product_category"
MANUFACTURER = "manufacturer_normalized"
MODEL = "model_normalized"
REPORT_DATE = "report_date"
PUBLICATION_DATE = "publication_date"
MONTH = "report_month"
COUNT_METRICS = (
    "complaint_count",
    "injury_report_count",
    "fire_related_report_count",
    "overheating_related_report_count",
)
INPUT_FEATURE_COLUMNS = (
    "current_month_complaint_count_available",
    "complaint_count_previous_month",
    "complaint_count_previous_3_months",
    "complaint_count_previous_6_months",
    "complaint_count_previous_12_months",
    "complaint_count_growth_1_month",
    "complaint_count_growth_3_months",
    "complaint_count_growth_6_months",
    "injury_report_count_previous_month",
    "fire_related_report_count_previous_month",
    "overheating_related_report_count_previous_month",
    "current_month_injury_report_count_available",
    "current_month_fire_related_report_count_available",
    "current_month_overheating_report_count_available",
)
OUTPUT_FILENAMES = (
    "product_month_features.csv",
    "category_month_features.csv",
    "product_clustering_features.csv",
    "category_clustering_features.csv",
)
CLUSTER_RAW_FEATURES = (
    "total_complaint_count",
    "average_monthly_complaint_count",
    "monthly_complaint_count_std",
    "injury_report_proportion_known",
    "fire_related_report_proportion",
    "overheating_related_report_proportion",
)
CLUSTER_SCALE_INPUTS = (
    "total_complaint_count_log1p",
    "average_monthly_complaint_count_log1p",
    "monthly_complaint_count_std_log1p",
    "injury_report_proportion_known",
    "fire_related_report_proportion",
    "overheating_related_report_proportion",
)


def _required_columns(frame: pd.DataFrame) -> None:
    required = (
        PRODUCT_KEY,
        IDENTIFIER_STATUS,
        CATEGORY,
        MANUFACTURER,
        MODEL,
        REPORT_DATE,
        PUBLICATION_DATE,
        "injury_reported",
        "fire_related",
        "overheating_related",
    )
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"Cleaned dataset is missing required columns: {missing}")


def _as_nullable_boolean(values: pd.Series, column: str) -> pd.Series:
    """Parse true/false flags without converting unknown values to false."""
    if pd.api.types.is_bool_dtype(values.dtype):
        return values.astype("boolean")

    text = values.astype("string").str.strip().str.casefold()
    parsed = text.map({"true": True, "false": False})
    unexpected = values.notna() & text.ne("") & parsed.isna()
    if unexpected.any():
        examples = values.loc[unexpected].astype("string").drop_duplicates().head(5).tolist()
        raise ValueError(f"Unexpected values in {column}: {examples}")
    return parsed.astype("boolean")


def load_cleaned_data(path: Path = DEFAULT_INPUT) -> tuple[pd.DataFrame, dict[str, int]]:
    """Load only the cleaned columns used by this feature-engineering step."""
    if not path.is_file():
        raise FileNotFoundError(f"Cleaned incidents file not found: {path}")
    columns = [
        PRODUCT_KEY,
        IDENTIFIER_STATUS,
        CATEGORY,
        MANUFACTURER,
        MODEL,
        REPORT_DATE,
        PUBLICATION_DATE,
        "injury_reported",
        "fire_related",
        "overheating_related",
    ]
    try:
        frame = pd.read_csv(
            path,
            usecols=columns,
            low_memory=False,
            dtype={
                PRODUCT_KEY: "string",
                IDENTIFIER_STATUS: "string",
                CATEGORY: "string",
                MANUFACTURER: "string",
                MODEL: "string",
            },
        )
    except (OSError, UnicodeError, pd.errors.ParserError, ValueError) as error:
        raise RuntimeError(f"Could not read cleaned incidents from {path}: {error}") from error
    _required_columns(frame)

    source_dates = frame[REPORT_DATE].astype("string")
    frame[REPORT_DATE] = pd.to_datetime(frame[REPORT_DATE], errors="coerce")
    nonblank_report_dates = source_dates.notna() & source_dates.str.strip().ne("")
    date_errors = int((nonblank_report_dates & frame[REPORT_DATE].isna()).sum())
    source_publication_dates = frame[PUBLICATION_DATE].astype("string")
    frame[PUBLICATION_DATE] = pd.to_datetime(frame[PUBLICATION_DATE], errors="coerce")
    nonblank_publication_dates = (
        source_publication_dates.notna()
        & source_publication_dates.str.strip().ne("")
    )
    publication_date_errors = int(
        (nonblank_publication_dates & frame[PUBLICATION_DATE].isna()).sum()
    )
    for column in ("injury_reported", "fire_related", "overheating_related"):
        frame[column] = _as_nullable_boolean(frame[column], column)

    metrics = {
        "source_records": len(frame),
        "report_date_parse_errors": date_errors,
        "publication_date_parse_errors": publication_date_errors,
        "missing_report_dates": int(frame[REPORT_DATE].isna().sum()),
        "missing_publication_dates": int(frame[PUBLICATION_DATE].isna().sum()),
    }
    LOGGER.info("Loaded %s cleaned incident records from %s", f"{len(frame):,}", path)
    return frame, metrics


def _prepare_rows(frame: pd.DataFrame, entity_column: str) -> pd.DataFrame:
    """Add report-month counts while retaining all input incident rows."""
    use = frame.loc[
        frame[entity_column].notna() & frame[REPORT_DATE].notna()
    ].copy()
    use[MONTH] = use[REPORT_DATE].dt.to_period("M")
    use["publication_month"] = use[PUBLICATION_DATE].dt.to_period("M")
    use["complaint_count"] = 1
    use["injury_report_count"] = (
        use["injury_reported"].eq(True).fillna(False).astype("int8")
    )
    use["fire_related_report_count"] = (
        use["fire_related"].eq(True).fillna(False).astype("int8")
    )
    use["overheating_related_report_count"] = (
        use["overheating_related"].eq(True).fillna(False).astype("int8")
    )
    return use


def _cohort_table(rows: pd.DataFrame, entity_column: str) -> pd.DataFrame:
    """Summarize reports by report month and publication month for cutoff filtering."""
    published = rows.loc[rows["publication_month"].notna()]
    if published.empty:
        return pd.DataFrame(
            columns=[entity_column, MONTH, "publication_month", *COUNT_METRICS]
        )
    return (
        published.groupby(
            [entity_column, MONTH, "publication_month"], sort=False, dropna=True
        )[list(COUNT_METRICS)]
        .sum()
        .reset_index()
    )


def _sum_window(
    monthly: pd.DataFrame,
    entity_column: str,
    entity_ids: pd.Index,
    start: pd.Period,
    end: pd.Period,
) -> pd.DataFrame:
    """Sum monthly counts for a window, using zero only within observed coverage."""
    if start > end:
        return pd.DataFrame(0, index=entity_ids, columns=COUNT_METRICS, dtype="int64")
    months = monthly.index.get_level_values(MONTH)
    selected = monthly.loc[(months >= start) & (months <= end)]
    if selected.empty:
        return pd.DataFrame(0, index=entity_ids, columns=COUNT_METRICS, dtype="int64")
    result = selected.groupby(level=entity_column, sort=False)[list(COUNT_METRICS)].sum()
    return result.reindex(entity_ids, fill_value=0)


def _add_monthly_chunk(
    *,
    cohorts: pd.DataFrame,
    entity_column: str,
    group_metadata: pd.DataFrame,
    first_months: pd.Series,
    target_counts: pd.Series,
    feature_month: pd.Period,
    first_report_month: pd.Period,
    first_publication_month: pd.Period,
    output_path: Path,
    include_all_groups: bool,
    is_first_chunk: bool,
) -> dict[str, Any]:
    """Create and append the single chronological month slice."""
    available_cohorts = cohorts.loc[
        (cohorts["publication_month"] <= feature_month)
        & (cohorts[MONTH] <= feature_month)
    ]
    if available_cohorts.empty:
        monthly = pd.DataFrame(
            columns=COUNT_METRICS,
            index=pd.MultiIndex.from_arrays(
                [[], []], names=[entity_column, MONTH]
            ),
        )
    else:
        monthly = available_cohorts.groupby(
            [entity_column, MONTH], sort=False
        )[list(COUNT_METRICS)].sum()

    if include_all_groups:
        active_ids = group_metadata.index
    else:
        active_ids = group_metadata.index[first_months.le(feature_month)]
    active_ids = active_ids.sort_values()
    chunk = group_metadata.loc[active_ids].reset_index()
    chunk["feature_month"] = str(feature_month)
    target_month = feature_month + 1
    chunk["target_month"] = str(target_month)

    month_counts = _sum_window(
        monthly, entity_column, active_ids, feature_month, feature_month
    )
    feature_values: dict[str, pd.Series] = {
        "current_month_complaint_count_available": month_counts["complaint_count"],
        "current_month_injury_report_count_available": month_counts[
            "injury_report_count"
        ],
        "current_month_fire_related_report_count_available": month_counts[
            "fire_related_report_count"
        ],
        "current_month_overheating_report_count_available": month_counts[
            "overheating_related_report_count"
        ],
    }

    windows = {
        1: (feature_month - 1, feature_month - 1),
        3: (feature_month - 3, feature_month - 1),
        6: (feature_month - 6, feature_month - 1),
        12: (feature_month - 12, feature_month - 1),
    }
    window_sums: dict[int, pd.DataFrame] = {}
    for width, (start, end) in windows.items():
        window_sums[width] = _sum_window(
            monthly, entity_column, active_ids, start, end
        )
        feature_values[f"complaint_count_previous_{'month' if width == 1 else f'{width}_months'}"] = (
            window_sums[width]["complaint_count"]
        )
    feature_values["injury_report_count_previous_month"] = window_sums[1][
        "injury_report_count"
    ]
    feature_values["fire_related_report_count_previous_month"] = window_sums[1][
        "fire_related_report_count"
    ]
    feature_values["overheating_related_report_count_previous_month"] = window_sums[1][
        "overheating_related_report_count"
    ]

    prior_month = _sum_window(
        monthly, entity_column, active_ids, feature_month - 2, feature_month - 2
    )
    prior_3_months = _sum_window(
        monthly, entity_column, active_ids, feature_month - 6, feature_month - 4
    )
    prior_6_months = _sum_window(
        monthly, entity_column, active_ids, feature_month - 12, feature_month - 7
    )
    feature_values["complaint_count_growth_1_month"] = (
        window_sums[1]["complaint_count"] - prior_month["complaint_count"]
    )
    feature_values["complaint_count_growth_3_months"] = (
        window_sums[3]["complaint_count"] - prior_3_months["complaint_count"]
    )
    feature_values["complaint_count_growth_6_months"] = (
        window_sums[6]["complaint_count"] - prior_6_months["complaint_count"]
    )

    # A missing window is unknown when it reaches before the export's date coverage.
    history_start_by_column = {
        "complaint_count_previous_month": feature_month - 1,
        "complaint_count_previous_3_months": feature_month - 3,
        "complaint_count_previous_6_months": feature_month - 6,
        "complaint_count_previous_12_months": feature_month - 12,
        "injury_report_count_previous_month": feature_month - 1,
        "fire_related_report_count_previous_month": feature_month - 1,
        "overheating_related_report_count_previous_month": feature_month - 1,
        "complaint_count_growth_1_month": feature_month - 2,
        "complaint_count_growth_3_months": feature_month - 6,
        "complaint_count_growth_6_months": feature_month - 12,
    }
    if feature_month < first_publication_month:
        unavailable_columns = tuple(feature_values)
    else:
        unavailable_columns = tuple(
            name
            for name, start in history_start_by_column.items()
            if start < first_report_month
        )
    for name in unavailable_columns:
        if name in feature_values:
            feature_values[name] = pd.Series(np.nan, index=active_ids)

    for name, values in feature_values.items():
        chunk[name] = values.reindex(active_ids).to_numpy()

    target_index = pd.MultiIndex.from_arrays(
        [active_ids, [target_month] * len(active_ids)],
        names=[entity_column, MONTH],
    )
    chunk["next_month_complaint_count"] = (
        target_counts.reindex(target_index, fill_value=0).to_numpy(dtype="int64")
    )

    feature_months = pd.PeriodIndex(chunk["feature_month"], freq="M")
    target_months = pd.PeriodIndex(chunk["target_month"], freq="M")
    if not bool((target_months == feature_months + 1).all()):
        raise AssertionError("Target month must immediately follow the feature month.")
    if not bool((available_cohorts[MONTH] <= feature_month).all()) or not bool(
        (available_cohorts["publication_month"] <= feature_month).all()
    ):
        raise AssertionError("A future report or publication entered an input feature.")

    duplicate_count = int(chunk.duplicated([entity_column, "feature_month"]).sum())
    if duplicate_count:
        raise AssertionError(f"Found {duplicate_count} duplicate group-month rows.")
    if not chunk.empty:
        chunk.to_csv(
            output_path,
            mode="w" if is_first_chunk else "a",
            header=is_first_chunk,
            index=False,
        )

    numeric_columns = [*INPUT_FEATURE_COLUMNS, "next_month_complaint_count"]
    numeric = chunk[numeric_columns].apply(pd.to_numeric, errors="coerce")
    infinite_values = int(np.isinf(numeric.to_numpy(dtype="float64")).sum())
    complete_mask = numeric[list(INPUT_FEATURE_COLUMNS)].notna().all(axis=1)
    target_values = chunk["next_month_complaint_count"]
    return {
        "rows": len(chunk),
        "missing_values": {
            column: int(chunk[column].isna().sum()) for column in chunk.columns
        },
        "infinite_values": infinite_values,
        "duplicate_group_month_rows": duplicate_count,
        "complete_predictor_rows": int(complete_mask.sum()),
        "groups_with_complete_predictors": int(
            chunk.loc[complete_mask, entity_column].nunique()
        ),
        "complete_group_ids": chunk.loc[complete_mask, entity_column].drop_duplicates().tolist(),
        "target_zero_rows": int(target_values.eq(0).sum()),
        "target_positive_rows": int(target_values.gt(0).sum()),
        "max_target_value": int(target_values.max()) if not target_values.empty else 0,
        "first_feature_month": str(feature_month) if not chunk.empty else None,
        "last_feature_month": str(feature_month) if not chunk.empty else None,
        "target_month_offset_valid": bool(
            (target_months == feature_months + 1).all()
        ),
    }


def _write_monthly_features(
    rows: pd.DataFrame,
    entity_column: str,
    metadata_columns: Iterable[str],
    output_path: Path,
    *,
    include_all_groups: bool = False,
    coverage_first_report_month: pd.Period | None = None,
    coverage_first_publication_month: pd.Period | None = None,
) -> dict[str, Any]:
    """Write a complete chronological panel, one feature month at a time."""
    if rows.empty:
        raise ValueError(f"No dated rows available for {entity_column} monthly features.")
    panel_first_month = rows[MONTH].min()
    if coverage_first_report_month is not None:
        coverage_first_report_month = min(
            coverage_first_report_month, panel_first_month
        )
    else:
        coverage_first_report_month = panel_first_month
    last_report_month = rows[MONTH].max()
    last_complete_report_month = last_report_month
    last_feature_month = last_complete_report_month - 1
    if last_feature_month < panel_first_month:
        raise ValueError("At least three report months are needed to create a future target.")

    group_first_month = rows.groupby(entity_column, sort=True)[MONTH].min()
    metadata = rows.groupby(entity_column, sort=True)[list(metadata_columns)].first()
    metadata = metadata.join(group_first_month.rename("first_report_month"))
    first_months = metadata.pop("first_report_month")
    target_counts = rows.groupby([entity_column, MONTH], sort=False).size()

    cohorts = _cohort_table(rows, entity_column)
    publication_months = cohorts["publication_month"]
    if publication_months.empty:
        raise ValueError("No publication dates are available for cutoff-aware features.")
    first_publication_month = publication_months.min()
    if coverage_first_publication_month is not None:
        first_publication_month = min(
            coverage_first_publication_month, first_publication_month
        )
    feature_months = pd.period_range(
        panel_first_month, last_feature_month, freq="M"
    )

    totals: dict[str, Any] = {
        "rows": 0,
        "missing_values": {},
        "infinite_values": 0,
        "duplicate_group_month_rows": 0,
        "complete_predictor_rows": 0,
        "target_zero_rows": 0,
        "target_positive_rows": 0,
        "max_target_value": 0,
        "groups_with_complete_predictors": set(),
        "chronological": True,
        "target_month_offset_valid": True,
        "last_written_month": None,
    }
    for index, feature_month in enumerate(feature_months):
        chunk_metrics = _add_monthly_chunk(
            cohorts=cohorts,
            entity_column=entity_column,
            group_metadata=metadata,
            first_months=first_months,
            target_counts=target_counts,
            feature_month=feature_month,
            first_report_month=coverage_first_report_month,
            first_publication_month=first_publication_month,
            output_path=output_path,
            include_all_groups=include_all_groups,
            is_first_chunk=index == 0,
        )
        totals["rows"] += chunk_metrics["rows"]
        totals["infinite_values"] += chunk_metrics["infinite_values"]
        totals["duplicate_group_month_rows"] += chunk_metrics[
            "duplicate_group_month_rows"
        ]
        totals["complete_predictor_rows"] += chunk_metrics["complete_predictor_rows"]
        totals["target_zero_rows"] += chunk_metrics["target_zero_rows"]
        totals["target_positive_rows"] += chunk_metrics["target_positive_rows"]
        totals["max_target_value"] = max(
            totals["max_target_value"], chunk_metrics["max_target_value"]
        )
        for column, count in chunk_metrics["missing_values"].items():
            totals["missing_values"][column] = (
                totals["missing_values"].get(column, 0) + count
            )
        if chunk_metrics["rows"]:
            first_month = chunk_metrics["first_feature_month"]
            if totals["last_written_month"] is not None and first_month < totals[
                "last_written_month"
            ]:
                totals["chronological"] = False
            totals["last_written_month"] = chunk_metrics["last_feature_month"]
            totals["target_month_offset_valid"] &= chunk_metrics[
                "target_month_offset_valid"
            ]

        # The panel may contain many rows; keep group IDs as a set, not whole chunks.
        if chunk_metrics["rows"]:
            totals["groups_with_complete_predictors"].update(
                chunk_metrics.get("complete_group_ids", ())
            )

    totals["groups_with_complete_predictors"] = len(
        totals["groups_with_complete_predictors"]
    )
    totals["first_report_month"] = str(coverage_first_report_month)
    totals["last_complete_report_month"] = str(last_complete_report_month)
    totals["last_feature_month"] = str(last_feature_month)
    totals["group_count"] = (
        int(metadata.index.nunique())
        if include_all_groups
        else int(first_months.le(last_feature_month).sum())
    )
    return totals


def _clustering_summary(
    rows: pd.DataFrame,
    entity_column: str,
    metadata_columns: Iterable[str],
    *,
    first_month: pd.Period,
    last_month: pd.Period,
    product_groups: bool,
) -> pd.DataFrame:
    """Summarize group complaint patterns with zero-filled gaps inside coverage."""
    if rows.empty:
        raise ValueError(f"No dated rows available for {entity_column} clustering.")
    monthly = rows.groupby([entity_column, MONTH], sort=False).size().rename("count")
    total = monthly.groupby(level=entity_column).sum().rename("total_complaint_count")
    sum_squares = monthly.pow(2).groupby(level=entity_column).sum()
    observed_bounds = rows.groupby(entity_column, sort=True)[MONTH].agg(["min", "max"])

    if product_groups:
        start_ordinals = observed_bounds["min"].map(lambda value: value.ordinal)
        end_ordinals = observed_bounds["max"].map(lambda value: value.ordinal)
    else:
        start_ordinals = pd.Series(first_month.ordinal, index=total.index)
        end_ordinals = pd.Series(last_month.ordinal, index=total.index)
    span = (end_ordinals - start_ordinals + 1).reindex(total.index).astype("int64")
    average = total / span
    variance = (sum_squares.reindex(total.index, fill_value=0) / span) - average.pow(2)
    deviation = np.sqrt(variance.clip(lower=0))

    flags = rows.assign(
        _injury_true=rows["injury_reported"].eq(True).fillna(False).astype("int8"),
        _injury_known=rows["injury_reported"].notna().astype("int8"),
        _fire_true=rows["fire_related"].eq(True).fillna(False).astype("int8"),
        _fire_known=rows["fire_related"].notna().astype("int8"),
        _overheat_true=rows["overheating_related"].eq(True).fillna(False).astype("int8"),
        _overheat_known=rows["overheating_related"].notna().astype("int8"),
    )
    flag_summary = flags.groupby(entity_column, sort=True).agg(
        injury_true=("_injury_true", "sum"),
        injury_known=("_injury_known", "sum"),
        fire_true=("_fire_true", "sum"),
        fire_known=("_fire_known", "sum"),
        overheating_true=("_overheat_true", "sum"),
        overheating_known=("_overheat_known", "sum"),
    )
    result = pd.DataFrame(index=total.index)
    result["total_complaint_count"] = total
    result["average_monthly_complaint_count"] = average
    result["monthly_complaint_count_std"] = deviation
    result["injury_report_proportion_known"] = (
        flag_summary["injury_true"]
        .div(flag_summary["injury_known"].replace(0, np.nan))
        .reindex(total.index)
    )
    result["fire_related_report_proportion"] = (
        flag_summary["fire_true"]
        .div(flag_summary["fire_known"].replace(0, np.nan))
        .reindex(total.index)
    )
    result["overheating_related_report_proportion"] = (
        flag_summary["overheating_true"]
        .div(flag_summary["overheating_known"].replace(0, np.nan))
        .reindex(total.index)
    )
    result = result.join(
        rows.groupby(entity_column, sort=True)[list(metadata_columns)].first()
    )
    return result.reset_index()


def _scale_clustering_features(
    summary: pd.DataFrame, entity_column: str
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Log-compress skewed counts, then standardize complete numeric rows."""
    result = summary.copy()
    count_columns = (
        "total_complaint_count",
        "average_monthly_complaint_count",
        "monthly_complaint_count_std",
    )
    for column in count_columns:
        result[f"{column}_log1p"] = np.log1p(result[column].astype("float64"))
    scale_inputs = list(CLUSTER_SCALE_INPUTS)
    scale_values = result[scale_inputs].to_numpy(dtype="float64")
    finite_rows = np.isfinite(scale_values).all(axis=1)
    usable = result.loc[finite_rows].copy()
    if usable.empty:
        raise ValueError(f"No complete numeric rows available for {entity_column} scaling.")

    scaler = StandardScaler()
    scaled = scaler.fit_transform(usable[scale_inputs].to_numpy(dtype="float64"))
    for index, source_column in enumerate(scale_inputs):
        destination = (
            source_column.removesuffix("_log1p")
            if source_column.endswith("_log1p")
            else source_column
        )
        usable[f"{destination}_scaled"] = scaled[:, index]
    validation = {
        "candidate_groups": len(summary),
        "usable_groups": len(usable),
        "groups_without_complete_numeric_features": len(summary) - len(usable),
        "missing_values": int(usable.isna().sum().sum()),
        "infinite_values": int(
            np.isinf(usable.select_dtypes(include=[np.number]).to_numpy(dtype="float64")).sum()
        ),
    }
    return usable, validation


def _markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "_No rows._"
    columns = [str(column) for column in frame.columns]
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in frame.itertuples(index=False, name=None):
        cells = [str(value).replace("|", "\\|").replace("\n", " ") for value in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _report_text(metrics: dict[str, Any], context_reports: list[dict[str, str]]) -> str:
    product = metrics["product_month"]
    category = metrics["category_month"]
    product_cluster = metrics["product_clustering"]
    category_cluster = metrics["category_clustering"]
    input_info = metrics["input"]
    missing_rows = []
    for dataset_name, summary in (
        ("Product-month", product),
        ("Category-month", category),
    ):
        for column, count in summary["missing_values"].items():
            if count:
                missing_rows.append(
                    {"dataset": dataset_name, "column": column, "missing_cells": f"{count:,}"}
                )
    missing_table = _markdown_table(pd.DataFrame(missing_rows))
    context_lines = [
        f"- `{item['path']}`: "
        f"{'read' if item['available'] == 'true' else 'not found'}."
        for item in context_reports
    ]
    statuses = metrics["identifier_status_counts"]
    return "\n".join(
        [
            "# Feature Engineering Report",
            "",
            "## Scope and input",
            "",
            "- This step prepares monthly complaint-count features and scaled clustering inputs only. No Random Forest, K-Means, recall-labeling, or dashboard work was performed.",
            f"- Input: `{metrics['input_path']}`.",
            f"- Cleaned records read: **{input_info['source_records']:,}**.",
            f"- Report Date range: **{metrics['report_date_min']} to {metrics['report_date_max']}**.",
            f"- Publication Date range: **{metrics['publication_date_min']} to {metrics['publication_date_max']}**.",
            f"- Report Date parse errors: {input_info['report_date_parse_errors']:,}; missing Report Dates: {input_info['missing_report_dates']:,}; missing Publication Dates: {input_info['missing_publication_dates']:,}.",
            f"- The latest Report Date month, **{metrics['latest_report_month']}**, is partial in this export. The final target month is limited to **{metrics['last_complete_report_month']}**, the prior month with later Report Dates observed; this is provisional completeness, not a publisher guarantee.",
            "",
            "Prior reports reviewed:",
            *context_lines,
            "",
            "## Product and category groups",
            "",
            f"- Product candidate groups meeting `product_identifier_status == candidate_only`: **{metrics['product_candidate_groups']:,}**. They are exact normalized manufacturer+model candidate keys, not verified products.",
            f"- Product records excluded from product grouping by identifier status: **{metrics['product_excluded_records']:,}**.",
            "- Ambiguous candidate keys and unreliable/missing model identifiers are excluded from product-level outputs. All dated records with a category remain in category-level fallback outputs.",
            "- No report IDs, product names, manufacturer strings, or group identifiers are encoded as numeric model inputs. Candidate identifiers and category names are retained only as metadata.",
            "",
            "| Identifier status | Records |",
            "|---|---:|",
            *[
                f"| `{status}` | {count:,} |"
                for status, count in sorted(statuses.items())
            ],
            "",
            "## Product-month and category-month datasets",
            "",
            f"- Product-month rows written: **{product['rows']:,}** across **{product['group_count']:,}** eligible candidate groups.",
            f"- Product-month rows with all numeric predictors available: **{product['complete_predictor_rows']:,}**; eligible groups represented in those rows: **{product['groups_with_complete_predictors']:,}**.",
            f"- Category-month rows written: **{category['rows']:,}** across **{category['group_count']:,}** categories.",
            f"- Category-month rows with all numeric predictors available: **{category['complete_predictor_rows']:,}**.",
            f"- Both panels use `feature_month` and `target_month`; the target is `next_month_complaint_count`, the next month's Report Date count from the retrospective export.",
            f"- Product next-month targets: **{product['target_positive_rows']:,} positive-count rows** and **{product['target_zero_rows']:,} zero-count rows** ({product['target_zero_rows'] / max(product['rows'], 1):.3%} zero; maximum count {product['max_target_value']}). Category targets: **{category['target_positive_rows']:,} positive-count rows** and **{category['target_zero_rows']:,} zero-count rows** (maximum count {category['max_target_value']}).",
            "- A zero target means no matching report with that Report Date month appears in this export; it does not mean there were no complaints, defects, or safety issues.",
            "",
            "### Monthly predictors created",
            "",
            "- Complaint counts in the previous 1, 3, 6, and 12 calendar months.",
            "- Complaint-count changes versus the immediately preceding month, preceding 3-month window, and preceding 6-month window. These are absolute count differences, not percentage growth.",
            "- Current feature-month complaint, injury, fire-keyword, and overheating-keyword counts, plus prior-month injury/fire/overheating counts.",
            "- For each feature month, input records are limited to Report Dates through that month and Publication Dates on or before that month's end. Publication Date is used as a retrospective availability proxy, not proof of exactly what was historically visible or unchanged.",
            "- Records with no Publication Date cannot contribute to input features. Future target counts use all matching Report Date records in the retrospective export, regardless of when those target-month reports were published.",
            "- Months with no matching published reports inside observed coverage are recorded as zero counts. Windows before the export's first Report Date or feature months before its first Publication Date remain missing, not zero-filled.",
            "",
            "### Missing values in monthly outputs",
            "",
            missing_table,
            "",
            "Missing history in early windows is retained as missing; it is not imputed. Fire and overheating counts are text-keyword signals, not verified hazard labels. Complaint totals are report counts, not defect rates.",
            "",
            "## Clustering feature datasets",
            "",
            f"- Product candidate groups: **{product_cluster['candidate_groups']:,}** summarized; **{product_cluster['usable_groups']:,}** have complete numeric features and were scaled; **{product_cluster['groups_without_complete_numeric_features']:,}** were excluded from the K-Means-ready output because at least one required ratio was unavailable.",
            f"- Category groups: **{category_cluster['candidate_groups']:,}** summarized; **{category_cluster['usable_groups']:,}** have complete numeric features and were scaled.",
            "- Each clustering dataset contains total complaints, average monthly complaints, monthly complaint-count standard deviation, injury proportion among reports with known injury status, and fire/overheating keyword proportions.",
            "- Count features are `log1p` transformed and all six numeric inputs are standardized using Scikit-learn `StandardScaler`. Raw values and transformed/scaled values are included; string identifiers/category labels are metadata and must not be passed to K-Means.",
            "- Product average and variability use the calendar span from each candidate group's first to last observed report month, with zero-count gaps inside that span. Category averages and variability use the complete Report Date month range through the last complete month.",
            "- The latest partial Report Date month is excluded from clustering summaries. Standardization was fit to these prepared rows; refit the scaler on each training fold when doing future chronological evaluation.",
            "",
            "## Validation",
            "",
            "| Check | Product-month | Category-month |",
            "|---|---:|---:|",
            f"| Duplicate group-month rows | {product['duplicate_group_month_rows']:,} | {category['duplicate_group_month_rows']:,} |",
            f"| Infinite numeric values | {product['infinite_values']:,} | {category['infinite_values']:,} |",
            f"| Chronological order | {'passed' if product['chronological'] else 'failed'} | {'passed' if category['chronological'] else 'failed'} |",
            f"| Target is exactly next calendar month | {'passed' if product['target_month_offset_valid'] else 'failed'} | {'passed' if category['target_month_offset_valid'] else 'failed'} |",
            "| Future input information | Filtered to Report Date and Publication Date cutoff | Filtered to Report Date and Publication Date cutoff |",
            "",
            "The feature builder asserts that predictor reports and their publication-month cutoffs do not exceed `feature_month`; target counts are calculated separately from the next Report Date month. Product candidate identity and publication history remain retrospective snapshot limitations.",
            "",
            "## Feasibility and recommendation",
            "",
            "- **Random Forest Regression:** a next-month report-count target is constructible, but the product panel has an extremely sparse target (almost all zero rows), so a product-level Random Forest is not a defensible first choice. The category-month dataset is the more defensible exploratory count-forecasting fallback because categories are more stable than self-reported manufacturer+model keys; however, 15 categories still provide few independent series and require chronological baseline comparisons.",
            "- Neither table supports a claim about defect rates, safety, or recall probability. The retrospective export cannot prove historical availability of every record/field, and the target counts are finalized snapshot Report Date counts.",
            "- **K-Means:** product clustering is technically feasible on the scaled candidate-group numeric features, with substantial identity uncertainty. Treat clusters as complaint-pattern groups for triage only, not confirmed products. Category clustering has just 15 groups and is suitable only for coarse exploratory comparison.",
            "- Recommended next phase: inspect these files and feature distributions, establish chronological training/validation/test periods, and compare simple count baselines before any model. Keep the final partial month excluded and fit scaling only on training data during evaluation.",
            "",
            "## Output files",
            "",
            *[f"- `data/processed/{filename}`." for filename in OUTPUT_FILENAMES],
            "- `reports/feature_engineering_report.md`.",
            "",
            "Run from the project root with `python -m src.feature_engineering`. Existing outputs are not overwritten unless `--overwrite` is supplied.",
            "",
        ]
    )


def _read_context_reports(paths: Iterable[Path]) -> list[dict[str, str]]:
    """Read available prior reports to preserve their stated project limitations."""
    results = []
    for path in paths:
        if path.is_file():
            try:
                content = path.read_text(encoding="utf-8")
            except (OSError, UnicodeError) as error:
                raise RuntimeError(f"Could not read prior report {path}: {error}") from error
            if not content.strip():
                raise ValueError(f"Prior report is empty: {path}")
            results.append({"path": str(path), "available": "true"})
        else:
            results.append({"path": str(path), "available": "false"})
    return results


def build_feature_datasets(
    frame: pd.DataFrame,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    report_path: Path = DEFAULT_REPORT,
    *,
    context_reports: Iterable[Path] = DEFAULT_CONTEXT_REPORTS,
    overwrite: bool = False,
    input_path: Path = DEFAULT_INPUT,
    input_metrics: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Create time-series and scaled group features without fitting a model."""
    _required_columns(frame)
    processed_dir = Path(processed_dir)
    report_path = Path(report_path)
    destinations = [processed_dir / name for name in OUTPUT_FILENAMES] + [report_path]
    existing = [path for path in destinations if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "Refusing to overwrite existing feature outputs; pass --overwrite to replace: "
            + ", ".join(str(path) for path in existing)
        )
    processed_dir.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    context = _read_context_reports(context_reports)

    clean = frame.copy()
    source_report_dates = clean[REPORT_DATE].astype("string")
    source_publication_dates = clean[PUBLICATION_DATE].astype("string")
    clean[REPORT_DATE] = pd.to_datetime(clean[REPORT_DATE], errors="coerce")
    clean[PUBLICATION_DATE] = pd.to_datetime(clean[PUBLICATION_DATE], errors="coerce")
    report_parse_errors = int(
        (
            source_report_dates.notna()
            & source_report_dates.str.strip().ne("")
            & clean[REPORT_DATE].isna()
        ).sum()
    )
    publication_parse_errors = int(
        (
            source_publication_dates.notna()
            & source_publication_dates.str.strip().ne("")
            & clean[PUBLICATION_DATE].isna()
        ).sum()
    )
    for column in ("injury_reported", "fire_related", "overheating_related"):
        clean[column] = _as_nullable_boolean(clean[column], column)

    valid_date_rows = clean.loc[clean[REPORT_DATE].notna()].copy()
    if valid_date_rows.empty:
        raise ValueError("No valid Report Dates are available for feature engineering.")
    valid_date_rows[MONTH] = valid_date_rows[REPORT_DATE].dt.to_period("M")
    all_report_months = valid_date_rows[MONTH]
    first_report_month = all_report_months.min()
    latest_report_month = all_report_months.max()
    last_complete_report_month = latest_report_month - 1
    if last_complete_report_month - 1 < first_report_month:
        raise ValueError("At least three report months are needed for next-month targets.")

    status_counts = (
        clean[IDENTIFIER_STATUS].value_counts(dropna=False).sort_index().astype(int).to_dict()
    )
    product_records = clean.loc[
        clean[IDENTIFIER_STATUS].eq("candidate_only") & clean[PRODUCT_KEY].notna()
    ].copy()
    product_rows = _prepare_rows(product_records, PRODUCT_KEY)
    product_rows = product_rows.loc[
        product_rows[MONTH] <= last_complete_report_month
    ].copy()
    category_rows = _prepare_rows(valid_date_rows, CATEGORY)
    category_rows = category_rows.loc[
        category_rows[MONTH] <= last_complete_report_month
    ].copy()
    if product_rows.empty or category_rows.empty:
        raise ValueError("No eligible product or category records in complete report months.")

    report_date_min = valid_date_rows[REPORT_DATE].min()
    report_date_max = valid_date_rows[REPORT_DATE].max()
    valid_publications = clean[PUBLICATION_DATE].dropna()
    if valid_publications.empty:
        raise ValueError("Publication Date is required for cutoff-aware predictors.")
    publication_date_min = valid_publications.min()
    publication_date_max = valid_publications.max()

    metrics: dict[str, Any] = {
        "input_path": str(input_path),
        "input": {
            "source_records": len(clean),
            "report_date_parse_errors": report_parse_errors,
            "publication_date_parse_errors": publication_parse_errors,
            "missing_report_dates": int(clean[REPORT_DATE].isna().sum()),
            "missing_publication_dates": int(clean[PUBLICATION_DATE].isna().sum()),
        },
        "report_date_min": report_date_min.date().isoformat(),
        "report_date_max": report_date_max.date().isoformat(),
        "publication_date_min": publication_date_min.date().isoformat(),
        "publication_date_max": publication_date_max.date().isoformat(),
        "latest_report_month": str(latest_report_month),
        "last_complete_report_month": str(last_complete_report_month),
        "product_candidate_groups": int(product_records[PRODUCT_KEY].nunique()),
        "product_excluded_records": int(
            len(clean)
            - (
                clean[IDENTIFIER_STATUS].eq("candidate_only")
                & clean[PRODUCT_KEY].notna()
            ).sum()
        ),
        "identifier_status_counts": status_counts,
    }
    if input_metrics is not None:
        metrics["input"].update(input_metrics)

    cluster_products = product_rows.copy()
    cluster_categories = category_rows.copy()

    with tempfile.TemporaryDirectory(
        prefix="feature-engineering-", dir=str(processed_dir)
    ) as temporary_directory:
        temporary = Path(temporary_directory)
        product_month_path = temporary / OUTPUT_FILENAMES[0]
        category_month_path = temporary / OUTPUT_FILENAMES[1]
        product_cluster_path = temporary / OUTPUT_FILENAMES[2]
        category_cluster_path = temporary / OUTPUT_FILENAMES[3]
        temporary_report = temporary / "feature_engineering_report.md"

        LOGGER.info("Building product-month features.")
        product_month = _write_monthly_features(
            product_rows,
            PRODUCT_KEY,
            (MANUFACTURER, MODEL),
            product_month_path,
            coverage_first_report_month=first_report_month,
            coverage_first_publication_month=valid_publications.min().to_period("M"),
        )
        LOGGER.info("Building category-month features.")
        category_month = _write_monthly_features(
            category_rows,
            CATEGORY,
            (),
            category_month_path,
            include_all_groups=True,
            coverage_first_report_month=first_report_month,
            coverage_first_publication_month=valid_publications.min().to_period("M"),
        )

        LOGGER.info("Preparing product clustering features.")
        product_summary = _clustering_summary(
            cluster_products,
            PRODUCT_KEY,
            (MANUFACTURER, MODEL),
            first_month=first_report_month,
            last_month=last_complete_report_month,
            product_groups=True,
        )
        product_clustering, product_cluster_metrics = _scale_clustering_features(
            product_summary, PRODUCT_KEY
        )
        product_clustering.to_csv(product_cluster_path, index=False)

        LOGGER.info("Preparing category clustering features.")
        category_summary = _clustering_summary(
            cluster_categories,
            CATEGORY,
            (),
            first_month=first_report_month,
            last_month=last_complete_report_month,
            product_groups=False,
        )
        category_clustering, category_cluster_metrics = _scale_clustering_features(
            category_summary, CATEGORY
        )
        category_clustering.to_csv(category_cluster_path, index=False)

        metrics["product_month"] = product_month
        metrics["category_month"] = category_month
        metrics["product_clustering"] = product_cluster_metrics
        metrics["category_clustering"] = category_cluster_metrics
        temporary_report.write_text(
            _report_text(metrics, context), encoding="utf-8"
        )

        for source, destination in zip(
            (
                product_month_path,
                category_month_path,
                product_cluster_path,
                category_cluster_path,
                temporary_report,
            ),
            destinations,
        ):
            source.replace(destination)

    LOGGER.info(
        "Feature engineering complete: %s product-month and %s category-month rows.",
        f"{metrics['product_month']['rows']:,}",
        f"{metrics['category_month']['rows']:,}",
    )
    return metrics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument(
        "--context-report",
        type=Path,
        action="append",
        help="Prior report to read (may be repeated); defaults to preprocessing, EDA, and feasibility reports.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing feature outputs after successful generation.",
    )
    arguments = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        frame, load_metrics = load_cleaned_data(arguments.input)
        metrics = build_feature_datasets(
            frame,
            arguments.processed_dir,
            arguments.report,
            context_reports=(
                arguments.context_report
                if arguments.context_report is not None
                else DEFAULT_CONTEXT_REPORTS
            ),
            overwrite=arguments.overwrite,
            input_path=arguments.input,
            input_metrics=load_metrics,
        )
    except (FileNotFoundError, FileExistsError, RuntimeError, ValueError, OSError) as error:
        LOGGER.error("%s", error)
        return 1
    LOGGER.info("Report written to %s", arguments.report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
