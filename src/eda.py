"""Exploratory analysis for the cleaned SaferProducts incident dataset.

This module describes report patterns; it does not estimate defect rates,
establish product safety, or train machine-learning models.
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "processed" / "cleaned_incidents.csv"
DEFAULT_PREPROCESSING_REPORT = PROJECT_ROOT / "reports" / "preprocessing_report.md"
DEFAULT_REPORT = PROJECT_ROOT / "reports" / "eda_report.md"
DEFAULT_FIGURES = PROJECT_ROOT / "reports" / "figures"
LOGGER = logging.getLogger(__name__)

CATEGORY = "product_category"
MANUFACTURER = "manufacturer_normalized"
MODEL = "model_normalized"
PRODUCT_KEY = "product_key_candidate"
IDENTIFIER_STATUS = "product_identifier_status"
REPORT_DATE = "report_date"
PUBLICATION_DATE = "publication_date"
SEVERITY = "injury_severity_normalized"


def load_cleaned_data(path: Path = DEFAULT_INPUT) -> pd.DataFrame:
    """Load cleaned CSV data and parse only the designated date features."""
    if not path.is_file():
        raise FileNotFoundError(f"Cleaned incident dataset not found: {path}")
    try:
        frame = pd.read_csv(
            path,
            low_memory=False,
            dtype={
                "Report No.": "string",
                "Model Name or Number": "string",
                "Serial Number": "string",
                "UPC": "string",
                "model_normalized": "string",
                "upc_normalized": "string",
                PRODUCT_KEY: "string",
            },
        )
    except (OSError, UnicodeError, pd.errors.ParserError) as error:
        raise RuntimeError(f"Could not read cleaned incident data from {path}: {error}") from error

    required = (CATEGORY, MANUFACTURER, MODEL, PRODUCT_KEY, IDENTIFIER_STATUS,
                REPORT_DATE, PUBLICATION_DATE, SEVERITY, "injury_reported",
                "death_reported", "fire_related", "overheating_related")
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"Cleaned dataset is missing EDA columns: {missing}")

    date_features = (
        REPORT_DATE,
        PUBLICATION_DATE,
        "sent_to_manufacturer_date",
        "date_manufactured",
        "purchase_date",
    )
    for column in date_features:
        if column not in frame.columns:
            continue
        frame[column] = pd.to_datetime(frame[column], errors="coerce")
    for column in ("injury_reported", "death_reported", "fire_related", "overheating_related"):
        frame[column] = frame[column].astype("boolean")
    LOGGER.info("Loaded %s cleaned incident records from %s", f"{len(frame):,}", path)
    return frame


def read_preprocessing_limitations(path: Path) -> dict[str, list[str]]:
    """Extract relevant existing report sections rather than duplicating preprocessing."""
    if not path.is_file():
        raise FileNotFoundError(f"Preprocessing report not found: {path}")
    text = path.read_text(encoding="utf-8")
    wanted = ("Identifier quality", "Date validation", "Readiness")
    sections: dict[str, list[str]] = {}
    current: str | None = None
    for line in text.splitlines():
        heading = re.match(r"^##\s+(.+?)\s*$", line)
        if heading:
            title = heading.group(1)
            current = title if title in wanted else None
            if current:
                sections[current] = []
            continue
        if current and line.strip():
            sections[current].append(line.strip())
    return sections


def _top_counts(
    frame: pd.DataFrame, column: str, *, limit: int = 10
) -> pd.Series:
    values = frame[column].dropna().astype("string").str.strip()
    values = values[values.ne("")]
    return values.value_counts().head(limit)


def _boolean_counts(frame: pd.DataFrame, column: str) -> dict[str, int]:
    values = frame[column].astype("boolean")
    return {
        "true": int(np.count_nonzero(values.eq(True).fillna(False).to_numpy())),
        "false": int(np.count_nonzero(values.eq(False).fillna(False).to_numpy())),
        "missing": int(values.isna().sum()),
    }


def _monthly_counts(frame: pd.DataFrame, column: str) -> pd.Series:
    dates = frame[column].dropna()
    if dates.empty:
        return pd.Series(dtype="int64", name="reports")
    monthly = dates.dt.to_period("M").value_counts().sort_index()
    full_range = pd.period_range(monthly.index.min(), monthly.index.max(), freq="M")
    return monthly.reindex(full_range, fill_value=0).rename("reports")


def _reliable_product_summary(frame: pd.DataFrame) -> dict[str, Any]:
    eligible = frame.loc[
        frame[IDENTIFIER_STATUS].eq("candidate_only")
        & frame[PRODUCT_KEY].notna()
    ].copy()
    if eligible.empty:
        return {
            "records": 0,
            "groups": 0,
            "groups_with_multiple_reports": 0,
            "groups_spanning_multiple_report_months": 0,
            "top_groups": pd.DataFrame(columns=["product_key", "reports", "months"]),
            "status_counts": frame[IDENTIFIER_STATUS].value_counts(),
        }
    eligible["_report_month"] = eligible[REPORT_DATE].dt.to_period("M")
    grouped = eligible.groupby(PRODUCT_KEY, dropna=True).agg(
        reports=(PRODUCT_KEY, "size"),
        months=("_report_month", "nunique"),
    )
    top = (
        grouped.sort_values(["reports", "months"], ascending=False)
        .head(10)
        .rename_axis("product_key")
        .reset_index()
    )
    return {
        "records": len(eligible),
        "groups": len(grouped),
        "groups_with_multiple_reports": int(grouped["reports"].gt(1).sum()),
        "groups_spanning_multiple_report_months": int(grouped["months"].gt(1).sum()),
        "top_groups": top,
        "status_counts": frame[IDENTIFIER_STATUS].value_counts(dropna=False),
    }


def calculate_eda(frame: pd.DataFrame) -> dict[str, Any]:
    """Calculate dataset, category, time, severity, and identifier summaries."""
    report_dates = frame[REPORT_DATE]
    publication_dates = frame[PUBLICATION_DATE]
    monthly = _monthly_counts(frame, REPORT_DATE)
    publication_monthly = _monthly_counts(frame, PUBLICATION_DATE)
    yearly = report_dates.dropna().dt.year.value_counts().sort_index().rename("reports")
    calendar_months = (
        report_dates.dropna().dt.month.value_counts().reindex(range(1, 13), fill_value=0)
    )
    calendar_month_names = calendar_months.rename(index=lambda month: pd.Timestamp(2000, month, 1).strftime("%B"))

    missing = pd.DataFrame({
        "missing": frame.isna().sum(),
        "missing_pct": frame.isna().mean().mul(100),
        "dtype": frame.dtypes.astype(str),
    }).sort_values(["missing", "missing_pct"], ascending=False)
    category_counts = _top_counts(frame, CATEGORY, limit=frame[CATEGORY].nunique(dropna=True))
    manufacturer_counts = _top_counts(
        frame, MANUFACTURER, limit=frame[MANUFACTURER].nunique(dropna=True)
    )
    severity_counts = _top_counts(frame, SEVERITY, limit=frame[SEVERITY].nunique(dropna=True))
    product_summary = _reliable_product_summary(frame)

    dates_valid = report_dates.dropna()
    latest = dates_valid.max() if not dates_valid.empty else pd.NaT
    latest_month_complete = bool(
        pd.notna(latest) and latest.normalize() == latest.to_period("M").end_time.normalize()
    )
    latest_year_complete = bool(
        pd.notna(latest) and latest.normalize() == latest.to_period("Y").end_time.normalize()
    )
    category_injury = (
        frame.dropna(subset=[CATEGORY])
        .groupby(CATEGORY)
        .agg(
            reports=(CATEGORY, "size"),
            injury_reports=("injury_reported", lambda values: int(values.eq(True).sum())),
            known_injury_status=("injury_reported", lambda values: int(values.notna().sum())),
            deaths=("death_reported", lambda values: int(values.eq(True).sum())),
        )
    )
    category_injury["injury_pct_of_known_status"] = (
        category_injury["injury_reports"] / category_injury["known_injury_status"] * 100
    )
    category_injury = category_injury.sort_values("reports", ascending=False)

    return {
        "rows": len(frame),
        "columns": len(frame.columns),
        "dtypes": frame.dtypes.astype(str),
        "missing": missing,
        "exact_duplicates": int(frame.duplicated().sum()),
        "category_counts": category_counts,
        "manufacturer_counts": manufacturer_counts,
        "severity_counts": severity_counts,
        "monthly_report_counts": monthly,
        "publication_monthly_counts": publication_monthly,
        "yearly_report_counts": yearly,
        "calendar_month_counts": calendar_month_names,
        "category_injury": category_injury,
        "report_start": dates_valid.min() if not dates_valid.empty else pd.NaT,
        "report_end": latest,
        "publication_start": publication_dates.min(),
        "publication_end": publication_dates.max(),
        "report_parse_missing": int(frame[REPORT_DATE].isna().sum()),
        "publication_parse_missing": int(frame[PUBLICATION_DATE].isna().sum()),
        "latest_month_complete": latest_month_complete,
        "latest_year_complete": latest_year_complete,
        "injury_counts": _boolean_counts(frame, "injury_reported"),
        "death_counts": _boolean_counts(frame, "death_reported"),
        "fire_counts": _boolean_counts(frame, "fire_related"),
        "overheating_counts": _boolean_counts(frame, "overheating_related"),
        "product_summary": product_summary,
        "manufacturer_unique": int(frame[MANUFACTURER].nunique(dropna=True)),
        "category_unique": int(frame[CATEGORY].nunique(dropna=True)),
        "model_unique": int(frame[MODEL].nunique(dropna=True)),
        "product_key_unique": int(frame[PRODUCT_KEY].nunique(dropna=True)),
    }


def create_charts(
    frame: pd.DataFrame, summary: dict[str, Any], figures_dir: Path
) -> list[Path]:
    """Save reproducible EDA charts under reports/figures."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    created: list[Path] = []

    def save(fig: plt.Figure, filename: str) -> None:
        path = figures_dir / filename
        fig.tight_layout()
        fig.savefig(path, dpi=160, bbox_inches="tight")
        plt.close(fig)
        created.append(path)
        LOGGER.info("Saved chart: %s", path)

    category_top = summary["category_counts"].head(10).sort_values()
    fig, axis = plt.subplots(figsize=(11, 6))
    sns.barplot(x=category_top.values, y=category_top.index, color="#3b82a0", ax=axis)
    axis.set(title="Top 10 Product Categories by Report Count",
             xlabel="Incident reports", ylabel="Product category")
    save(fig, "top_10_categories.png")

    monthly = summary["monthly_report_counts"]
    fig, axis = plt.subplots(figsize=(14, 5))
    if not monthly.empty:
        sns.lineplot(x=monthly.index.to_timestamp(), y=monthly.values, ax=axis, color="#236b8e")
    axis.set(title="Monthly SaferProducts Report Counts (Report Date)",
             xlabel="Report month", ylabel="Reports")
    axis.text(
        0.01, 0.97,
        "Counts by report date; not defect occurrence rates. Latest month may be partial.",
        transform=axis.transAxes, ha="left", va="top", fontsize=9,
    )
    save(fig, "monthly_report_trend.png")

    yearly = summary["yearly_report_counts"]
    fig, axis = plt.subplots(figsize=(13, 5))
    if not yearly.empty:
        sns.lineplot(x=yearly.index, y=yearly.values, marker="o", ax=axis, color="#527a44")
    axis.set(title="Yearly SaferProducts Report Counts (Report Date)",
             xlabel="Report year", ylabel="Reports")
    save(fig, "yearly_report_trend.png")

    severity = summary["severity_counts"].sort_values()
    fig, axis = plt.subplots(figsize=(11, 7))
    sns.barplot(x=severity.values, y=severity.index, color="#c27d43", ax=axis)
    axis.set(title="Primary Victim Severity Distribution",
             xlabel="Incident reports", ylabel="Reported severity")
    save(fig, "injury_severity_distribution.png")

    manufacturers = summary["manufacturer_counts"].head(10).sort_values()
    fig, axis = plt.subplots(figsize=(11, 6))
    sns.barplot(x=manufacturers.values, y=manufacturers.index, color="#71639a", ax=axis)
    axis.set(title="Top 10 Manufacturers by Report Count",
             xlabel="Incident reports", ylabel="Normalized manufacturer")
    save(fig, "top_10_manufacturers.png")

    signal_counts = pd.DataFrame(
        {
            "Reports": [
                summary["fire_counts"]["true"],
                summary["overheating_counts"]["true"],
            ]
        },
        index=["Fire-related keywords", "Overheating-related keywords"],
    )
    fig, axis = plt.subplots(figsize=(9, 4))
    sns.barplot(x=signal_counts["Reports"], y=signal_counts.index,
                color="#b2534a", ax=axis)
    axis.set(title="Narrative Keyword Indicator Counts",
             xlabel="Reports with keyword indicator", ylabel="")
    axis.text(
        0.01, 0.96, "Keyword indicators are not verified hazard labels.",
        transform=axis.transAxes, ha="left", va="top", fontsize=9,
    )
    save(fig, "fire_overheating_indicators.png")
    return created


def _fmt_date(value: Any) -> str:
    return str(value)[:10] if pd.notna(value) else "unavailable"


def _markdown_table(frame: pd.DataFrame, *, index: bool = True) -> str:
    if frame.empty:
        return "_No observed rows._"
    rendered = frame.reset_index() if index else frame.copy()

    def cell(value: Any) -> str:
        if pd.isna(value):
            return ""
        if isinstance(value, (float, np.floating)):
            return f"{value:.2f}"
        return str(value).replace("|", "\\|").replace("\n", " ")

    columns = [str(column) for column in rendered.columns]
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join("---" for _ in columns) + " |"
    rows = [
        "| " + " | ".join(cell(value) for value in row) + " |"
        for row in rendered.itertuples(index=False, name=None)
    ]
    return "\n".join([header, separator, *rows])


def write_eda_report(
    path: Path,
    frame: pd.DataFrame,
    summary: dict[str, Any],
    preprocessing_sections: dict[str, list[str]],
    figures_dir: Path,
) -> None:
    """Write observed results and cautious interpretation to Markdown."""
    top_categories = summary["category_counts"].head(10).rename("reports").to_frame()
    top_manufacturers = summary["manufacturer_counts"].head(10).rename("reports").to_frame()
    top_months = (
        summary["monthly_report_counts"].sort_values(ascending=False).head(10)
        .rename("reports").to_frame()
    )
    top_years = (
        summary["yearly_report_counts"].sort_values(ascending=False).head(10)
        .rename("reports").to_frame()
    )
    severity_table = summary["severity_counts"].rename("reports").to_frame()
    category_severity = summary["category_injury"].head(10).copy()
    key_summary = summary["product_summary"]
    latest_status = (
        "the latest month is complete through its calendar end"
        if summary["latest_month_complete"] else
        "partial or cannot be confirmed complete"
    )
    latest_year_status = (
        "complete"
        if summary["latest_year_complete"] else
        "incomplete/partial"
    )
    monthly_counts = summary["monthly_report_counts"]
    month_total = int(monthly_counts.sum())
    report_years = summary["yearly_report_counts"]
    report_total = int(summary["rows"])
    top_category = (
        f"{summary['category_counts'].index[0]} ({summary['category_counts'].iloc[0]:,})"
        if not summary["category_counts"].empty else "not available"
    )
    top_manufacturer = (
        f"{summary['manufacturer_counts'].index[0]} "
        f"({summary['manufacturer_counts'].iloc[0]:,})"
        if not summary["manufacturer_counts"].empty else "not available"
    )
    largest_month = (
        f"{summary['monthly_report_counts'].idxmax()} "
        f"({summary['monthly_report_counts'].max():,})"
        if not monthly_counts.empty else "not available"
    )
    largest_year = (
        f"{summary['yearly_report_counts'].idxmax()} "
        f"({summary['yearly_report_counts'].max():,})"
        if not report_years.empty else "not available"
    )
    calendar_peak = (
        f"{summary['calendar_month_counts'].idxmax()} "
        f"({summary['calendar_month_counts'].max():,} reports across available years)"
        if summary["calendar_month_counts"].sum() else "not available"
    )

    dtype_table = pd.DataFrame({
        "dtype": summary["dtypes"],
        "missing": summary["missing"]["missing"],
        "missing_pct": summary["missing"]["missing_pct"].map(lambda value: f"{value:.3f}%"),
    })
    dtype_table.index.name = "column"
    top_categories.index.name = "product_category"
    top_manufacturers.index.name = "manufacturer_normalized"
    top_months.index.name = "report_month"
    top_years.index.name = "report_year"
    severity_table.index.name = "severity"
    category_severity.index.name = "product_category"
    lines = [
        "# Exploratory Data Analysis Report",
        "",
        "## Dataset overview",
        "",
        "- Input: `data/processed/cleaned_incidents.csv` (read-only for this analysis).",
        f"- Shape: **{summary['rows']:,} rows × {summary['columns']} columns**.",
        f"- Exact duplicate rows in cleaned data: **{summary['exact_duplicates']:,}**.",
        f"- Report Date range: **{_fmt_date(summary['report_start'])} to {_fmt_date(summary['report_end'])}** "
        f"({summary['report_parse_missing']:,} missing/unparsed).",
        f"- Publication Date range: **{_fmt_date(summary['publication_start'])} to "
        f"{_fmt_date(summary['publication_end'])}** ({summary['publication_parse_missing']:,} missing/unparsed).",
        "- Report Date and Publication Date are distinct workflow events. Purchase Date and Date Manufactured are not used as incident dates.",
        "",
        "### Column types and missing values",
        "",
        _markdown_table(dtype_table, index=True),
        "",
        "Missingness below reflects the cleaned CSV as loaded for EDA; missing values are not imputed.",
        "",
        "### Distinct values",
        "",
        f"- Product categories: **{summary['category_unique']:,}**.",
        f"- Normalized manufacturer names: **{summary['manufacturer_unique']:,}**.",
        f"- Normalized model values (including placeholders converted to missing): **{summary['model_unique']:,}**.",
        f"- Nonmissing manufacturer+model candidate keys: **{summary['product_key_unique']:,}** (not verified product IDs).",
        "",
        "### Preprocessing limitations carried into EDA",
        "",
    ]
    for heading in ("Identifier quality", "Date validation", "Readiness"):
        lines.append(f"**{heading}**")
        lines.extend(preprocessing_sections.get(heading, ["- Section not found in preprocessing report."]))
        lines.append("")

    lines.extend([
        "## Category analysis",
        "",
        f"- Highest-count category: **{top_category}**.",
        "- Report counts describe reports in this public snapshot, not category-level defect rates or product exposure.",
        "",
        _markdown_table(top_categories),
        "",
        f"![Top 10 categories](figures/top_10_categories.png)",
        "",
        "## Time-based analysis",
        "",
        f"- Reports with parseable Report Date: {summary['rows'] - summary['report_parse_missing']:,}.",
        f"- Monthly bins covering observed range: {len(monthly_counts):,}; observed reports counted in bins: {month_total:,}.",
        f"- Highest individual report month: **{largest_month}**.",
        f"- Highest calendar month-of-year across the available dataset: **{calendar_peak}**.",
        f"- Highest report year: **{largest_year}**.",
        f"- Latest observed month is {latest_status}; latest year is {latest_year_status}. Comparisons with full prior years/months require care.",
        "",
        "Top monthly bins:",
        "",
        _markdown_table(top_months),
        "",
        "Top annual counts:",
        "",
        _markdown_table(top_years),
        "",
        f"![Monthly report counts](figures/monthly_report_trend.png)",
        "",
        f"![Yearly report counts](figures/yearly_report_trend.png)",
        "",
        "Counts use Report Date. They measure when reports were dated in the source, not when product failures occurred; they are not actual defect occurrence rates. Publication Date was analyzed separately and is not substituted for Report Date.",
        "",
        "## Severity and narrative indicators",
        "",
        f"- Injury-reported indicator: {summary['injury_counts']['true']:,} true, "
        f"{summary['injury_counts']['false']:,} false, {summary['injury_counts']['missing']:,} missing.",
        f"- Death-reported indicator: {summary['death_counts']['true']:,} true, "
        f"{summary['death_counts']['false']:,} false, {summary['death_counts']['missing']:,} missing.",
        f"- Fire-related keyword indicator: {summary['fire_counts']['true']:,} reports.",
        f"- Overheating-related keyword indicator: {summary['overheating_counts']['true']:,} reports.",
        "- Fire/overheating are keyword flags over free-text incident descriptions. They may include contextual or negated mentions and are not verified hazard labels.",
        "",
        _markdown_table(severity_table),
        "",
        f"![Severity distribution](figures/injury_severity_distribution.png)",
        "",
        f"![Fire and overheating indicators](figures/fire_overheating_indicators.png)",
        "",
        "### Severity by category (top 10 categories by volume)",
        "",
        _markdown_table(category_severity),
        "",
        "Injury percentages use records with a nonmissing injury indicator as the denominator (shown as `known_injury_status`); the percentage column is `injury_pct_of_known_status`. These are descriptive report proportions and do not adjust for sales, usage, or reporting propensity.",
        "",
        "## Product and manufacturer analysis",
        "",
        f"- Highest-count normalized manufacturer: **{top_manufacturer}**.",
        "",
        _markdown_table(top_manufacturers),
        "",
        f"![Top 10 manufacturers](figures/top_10_manufacturers.png)",
        "",
        f"- Records in identifier status `candidate_only` with nonmissing candidate keys: {key_summary['records']:,}.",
        f"- Candidate keys after excluding ambiguous/unreliable statuses: {key_summary['groups']:,}.",
        f"- Such keys with multiple reports: {key_summary['groups_with_multiple_reports']:,}; with reports across multiple Report Date months: {key_summary['groups_spanning_multiple_report_months']:,}.",
        f"- Candidate groups marked `ambiguous_candidate_key`: "
        f"{int(key_summary['status_counts'].get('ambiguous_candidate_key', 0)):,} reports.",
        "",
        _markdown_table(key_summary["top_groups"], index=False),
        "",
        "Model-level summaries above include only manufacturer+model candidate keys marked `candidate_only`; ambiguous and unreliable model identifiers are excluded. These keys still are not independently validated product identities. No approximate product-name merging was used.",
        "",
        "## EDA findings and future feature candidates",
        "",
        f"1. The dataset contains {summary['rows']:,} published consumer reports across "
        f"{summary['category_unique']:,} categories; the largest category and manufacturer by report volume are {top_category} and {top_manufacturer}.",
        f"2. Report counts span {_fmt_date(summary['report_start'])} to {_fmt_date(summary['report_end'])}; the largest individual month and year are {largest_month} and {largest_year}.",
        f"3. There are {key_summary['groups']:,} non-ambiguous manufacturer+model candidate groups available for descriptive analysis, but only {key_summary['groups_spanning_multiple_report_months']:,} span multiple report months; group identity still requires validation.",
        "4. Potential later features, subject to leakage review: report counts by category/model-candidate and Report Date; severity mix; distinct report counts; and conservative narrative indicators. For historical availability, Publication Date is the more relevant timestamp, but a snapshot does not prove what was visible or unchanged at each past cutoff.",
        "",
        "## Suitability and limitations",
        "",
        "- **Monthly report-count forecasting:** a monthly time series can be constructed and is useful for exploratory trend analysis. This EDA does not validate forecastability. Reporting practices, publication delays, changing dataset coverage, partial latest periods, and no exposure denominator mean counts should not be presented as defect rates.",
        "- **K-Means product groups:** there are candidate manufacturer+model groups, but conflicting brand/category values and self-reported model identifiers mean they are not reliable confirmed products. EDA is adequate to evaluate group quality; clustering should wait until feature scaling, category encoding, identifier validation, and inclusion rules are designed.",
        "- Consumer submissions are self-selected, and a complaint does not prove a product is defective. No recall labels were used.",
        "- Fire/overheating keyword features and candidate keys are signals for analysis only, not verified outcomes or product identities.",
        "",
        "## Run and outputs",
        "",
        "Run `python -m src.eda` from the project directory. Charts are saved under `reports/figures/`; this report is `reports/eda_report.md`. No cleaned or raw data files are modified.",
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_eda(
    input_path: Path = DEFAULT_INPUT,
    preprocessing_report: Path = DEFAULT_PREPROCESSING_REPORT,
    report_path: Path = DEFAULT_REPORT,
    figures_dir: Path = DEFAULT_FIGURES,
) -> dict[str, Any]:
    """Run analysis, save six charts and a Markdown report, and return summaries."""
    frame = load_cleaned_data(input_path)
    limitations = read_preprocessing_limitations(preprocessing_report)
    summary = calculate_eda(frame)
    charts = create_charts(frame, summary, figures_dir)
    write_eda_report(report_path, frame, summary, limitations, figures_dir)
    summary["charts"] = charts
    LOGGER.info(
        "EDA complete: %s rows, %s categories, %s manufacturers, %s charts.",
        f"{summary['rows']:,}",
        f"{summary['category_unique']:,}",
        f"{summary['manufacturer_unique']:,}",
        len(charts),
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument(
        "--preprocessing-report", type=Path, default=DEFAULT_PREPROCESSING_REPORT
    )
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--figures", type=Path, default=DEFAULT_FIGURES)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        run_eda(args.input, args.preprocessing_report, args.report, args.figures)
    except (FileNotFoundError, FileExistsError, ValueError, RuntimeError, OSError) as error:
        LOGGER.error("EDA failed: %s", error)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
