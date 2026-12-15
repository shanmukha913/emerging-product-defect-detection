"""Summarize the saved K-Means assignments using their original feature values."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from joblib import load

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = PROJECT_ROOT / "models" / "clustering" / "product_kmeans.joblib"
DEFAULT_ASSIGNMENTS = (
    PROJECT_ROOT / "data" / "processed" / "product_cluster_assignments.csv"
)
DEFAULT_FEATURES = (
    PROJECT_ROOT / "data" / "processed" / "product_clustering_features.csv"
)
DEFAULT_REPORT = PROJECT_ROOT / "reports" / "cluster_interpretation_report.md"
DEFAULT_FIGURES = PROJECT_ROOT / "reports" / "figures"
LOGGER = logging.getLogger(__name__)

IDENTIFIER_COLUMNS = (
    "product_key_candidate",
    "manufacturer_normalized",
    "model_normalized",
)
FEATURES = (
    "total_complaint_count",
    "average_monthly_complaint_count",
    "monthly_complaint_count_std",
    "injury_report_proportion_known",
    "fire_related_report_proportion",
    "overheating_related_report_proportion",
)
OUTPUT_FIGURES = (
    "cluster_interpretation_sizes.png",
    "cluster_interpretation_counts.png",
    "cluster_interpretation_proportions.png",
)


def _read_inputs(
    model_path: Path, assignments_path: Path, features_path: Path
) -> tuple[dict[str, Any], pd.DataFrame]:
    for path in (model_path, assignments_path, features_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required cluster interpretation input missing: {path}")
    try:
        model = load(model_path)
        assignments = pd.read_csv(assignments_path, low_memory=False)
        features = pd.read_csv(features_path, low_memory=False)
    except (OSError, EOFError, ValueError, UnicodeError, pd.errors.ParserError) as error:
        raise RuntimeError(f"Could not load cluster interpretation inputs: {error}") from error

    required_assignments = {*IDENTIFIER_COLUMNS, "cluster", "clustering_status"}
    required_features = {*IDENTIFIER_COLUMNS, *FEATURES}
    missing_assignments = sorted(required_assignments.difference(assignments.columns))
    missing_features = sorted(required_features.difference(features.columns))
    if missing_assignments or missing_features:
        raise ValueError(
            f"Missing assignment columns: {missing_assignments}; "
            f"missing feature columns: {missing_features}"
        )
    if model.get("selected_k") != 2 or model["kmeans"].n_clusters != 2:
        raise ValueError("This interpretation expects the existing saved K=2 model.")
    if assignments["product_key_candidate"].duplicated().any():
        raise ValueError("Duplicate candidate identifiers in assignments.")
    if features["product_key_candidate"].duplicated().any():
        raise ValueError("Duplicate candidate identifiers in original features.")

    joined = assignments.merge(
        features,
        on=list(IDENTIFIER_COLUMNS),
        how="outer",
        indicator=True,
        validate="one_to_one",
    )
    merge_counts = joined["_merge"].value_counts().to_dict()
    if merge_counts.get("left_only", 0) or merge_counts.get("right_only", 0):
        raise ValueError(
            f"Assignments and original feature rows do not match exactly: {merge_counts}"
        )
    LOGGER.info(
        "Verified %s assignment rows against %s original feature rows.",
        f"{len(assignments):,}",
        f"{len(features):,}",
    )
    return model, joined


def summarize_clusters(joined: pd.DataFrame) -> pd.DataFrame:
    """Calculate original-unit cluster profiles; do not include singleton exclusions."""
    clustered = joined.loc[
        joined["cluster"].notna()
        & joined["clustering_status"].eq("clustered_repeated_candidate_group")
    ].copy()
    if clustered.empty:
        raise ValueError("No assigned repeated-report candidate groups are available.")
    clustered["cluster"] = clustered["cluster"].astype(int)
    if set(clustered["cluster"].unique()) != {0, 1}:
        raise ValueError("Expected both saved K=2 cluster labels (0 and 1).")
    summary = (
        clustered.groupby("cluster", sort=True)
        .agg(
            candidate_group_count=("product_key_candidate", "size"),
            total_complaint_count_mean=("total_complaint_count", "mean"),
            total_complaint_count_median=("total_complaint_count", "median"),
            average_monthly_complaint_count_mean=(
                "average_monthly_complaint_count",
                "mean",
            ),
            average_monthly_complaint_count_median=(
                "average_monthly_complaint_count",
                "median",
            ),
            monthly_complaint_count_std_mean=("monthly_complaint_count_std", "mean"),
            injury_proportion_mean=("injury_report_proportion_known", "mean"),
            fire_keyword_proportion_mean=("fire_related_report_proportion", "mean"),
            overheating_keyword_proportion_mean=(
                "overheating_related_report_proportion",
                "mean",
            ),
        )
        .reset_index()
    )
    summary["share_of_clustered_groups"] = (
        summary["candidate_group_count"] / summary["candidate_group_count"].sum()
    )
    return summary


def _markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "_No cluster profiles available._"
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


def _plot_sizes(
    summary: pd.DataFrame, singleton_count: int, path: Path
) -> None:
    figure, axis = plt.subplots(figsize=(7, 4))
    labels = [f"Cluster {int(value)}" for value in summary["cluster"]]
    bars = axis.bar(
        labels,
        summary["candidate_group_count"],
        color=["#4472C4", "#ED7D31"],
    )
    for bar, count in zip(bars, summary["candidate_group_count"]):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{int(count):,}",
            ha="center",
            va="bottom",
        )
    axis.set_title("Repeated-report candidate groups assigned to each cluster")
    axis.set_ylabel("Candidate groups")
    axis.text(
        0.5,
        -0.22,
        f"{singleton_count:,} single-report groups are not clustered and are excluded from these bars.",
        transform=axis.transAxes,
        ha="center",
        fontsize=9,
    )
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def _plot_counts(summary: pd.DataFrame, path: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    labels = [f"Cluster {int(value)}" for value in summary["cluster"]]
    colors = ["#4472C4", "#ED7D31"]
    for axis, column, title, ylabel in (
        (
            axes[0],
            "total_complaint_count_mean",
            "Mean total reports per candidate group",
            "Reports",
        ),
        (
            axes[1],
            "average_monthly_complaint_count_mean",
            "Mean monthly count over observed span",
            "Reports per month in observed span",
        ),
    ):
        bars = axis.bar(labels, summary[column], color=colors)
        for bar, value in zip(bars, summary[column]):
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{value:.2f}",
                ha="center",
                va="bottom",
            )
        axis.set_title(title)
        axis.set_ylabel(ylabel)
        axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def _plot_proportions(summary: pd.DataFrame, path: Path) -> None:
    labels = ["Injury reported", "Fire keyword", "Overheating keyword"]
    feature_columns = (
        "injury_proportion_mean",
        "fire_keyword_proportion_mean",
        "overheating_keyword_proportion_mean",
    )
    x = range(len(labels))
    width = 0.34
    figure, axis = plt.subplots(figsize=(9, 4.5))
    for offset, row, color in zip(
        (-width / 2, width / 2),
        summary.itertuples(index=False),
        ("#4472C4", "#ED7D31"),
    ):
        values = [getattr(row, column) for column in feature_columns]
        bars = axis.bar(
            [position + offset for position in x],
            values,
            width,
            label=f"Cluster {int(row.cluster)}",
            color=color,
        )
        axis.bar_label(bars, fmt="{:.1%}", padding=2, fontsize=8)
    axis.set_xticks(list(x), labels)
    axis.set_ylim(0, 1.12)
    axis.set_ylabel("Mean proportion of reports (0–1)")
    axis.set_title("Mean injury and narrative keyword proportions")
    axis.legend()
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def _write_report(
    report_path: Path,
    summary: pd.DataFrame,
    *,
    assignment_rows: int,
    clustered_rows: int,
    singleton_rows: int,
    model_path: Path,
    assignments_path: Path,
    features_path: Path,
) -> None:
    display = summary.rename(
        columns={
            "candidate_group_count": "candidate_groups",
            "share_of_clustered_groups": "share_of_clustered_groups",
            "total_complaint_count_mean": "mean_total_reports",
            "total_complaint_count_median": "median_total_reports",
            "average_monthly_complaint_count_mean": "mean_monthly_count",
            "average_monthly_complaint_count_median": "median_monthly_count",
            "monthly_complaint_count_std_mean": "mean_monthly_variability",
            "injury_proportion_mean": "mean_injury_proportion",
            "fire_keyword_proportion_mean": "mean_fire_keyword_proportion",
            "overheating_keyword_proportion_mean": "mean_overheating_keyword_proportion",
        }
    )
    by_cluster = summary.set_index("cluster")
    cluster_zero = by_cluster.loc[0]
    cluster_one = by_cluster.loc[1]
    text = [
        "# K-Means Cluster Interpretation",
        "",
        "## What was analyzed",
        "",
        "- Loaded the saved K-Means model, saved cluster assignments, and original (unscaled) product clustering features. No model was fitted or changed.",
        f"- Saved model reports **K={2}** and requires at least two reports per candidate group for clustering.",
        f"- Verified a one-to-one match between **{assignment_rows:,}** assignment rows and original feature rows.",
        f"- K-Means assigned **{clustered_rows:,}** repeated-report manufacturer+model candidate groups. The other **{singleton_rows:,}** single-report groups remain in the assignment file with an explicit not-clustered status.",
        "- These are candidate groups made from normalized manufacturer and model text. They are not confirmed product identities.",
        "",
        "## Cluster sizes and original feature averages",
        "",
        "The table uses the original feature values, not the standardized values given to K-Means. Proportions are between 0 and 1.",
        "",
        _markdown_table(display),
        "",
        f"![Cluster sizes](figures/cluster_interpretation_sizes.png)",
        "",
        f"![Complaint count comparison](figures/cluster_interpretation_counts.png)",
        "",
        f"![Injury and keyword proportions](figures/cluster_interpretation_proportions.png)",
        "",
        "## Plain-English interpretation",
        "",
        f"- **Cluster 0 — {int(cluster_zero['candidate_group_count']):,} groups ({cluster_zero['share_of_clustered_groups']:.1%} of clustered groups):** these groups average {cluster_zero['total_complaint_count_mean']:.2f} reports in total (median {cluster_zero['total_complaint_count_median']:.0f}). Their mean monthly count over the observed span is {cluster_zero['average_monthly_complaint_count_mean']:.3f}, with mean monthly variation {cluster_zero['monthly_complaint_count_std_mean']:.3f}. In these reports, the mean injury proportion is {cluster_zero['injury_proportion_mean']:.1%}, fire-keyword proportion {cluster_zero['fire_keyword_proportion_mean']:.1%}, and overheating-keyword proportion {cluster_zero['overheating_keyword_proportion_mean']:.1%}. This is the larger, mostly lower-frequency / more spread-over-time complaint-pattern group.",
        f"- **Cluster 1 — {int(cluster_one['candidate_group_count']):,} groups ({cluster_one['share_of_clustered_groups']:.1%} of clustered groups):** these groups average {cluster_one['total_complaint_count_mean']:.2f} reports in total (median {cluster_one['total_complaint_count_median']:.0f}). Their mean monthly count over the observed span is {cluster_one['average_monthly_complaint_count_mean']:.3f}, with mean monthly variation {cluster_one['monthly_complaint_count_std_mean']:.3f}. The mean injury proportion is {cluster_one['injury_proportion_mean']:.1%}, fire-keyword proportion {cluster_one['fire_keyword_proportion_mean']:.1%}, and overheating-keyword proportion {cluster_one['overheating_keyword_proportion_mean']:.1%}. This is the smaller group with reports more concentrated within its observed time span.",
        "",
        "The monthly average and variation describe each candidate group from its first to last observed report month, with intervening zero-report months counted. They are retrospective summaries, not live rates or forecasts. Both groups have low median total counts, so avoid over-interpreting their difference.",
        "",
        "## Important cautions",
        "",
        "- A cluster is a mathematical grouping of complaint-pattern features. Neither cluster means a product is defective, dangerous, recalled, or safe.",
        "- Injury proportions are based on reports with known injury status. Fire and overheating proportions come from narrative keyword indicators and are not verified hazard labels.",
        "- Reports are self-selected and are not adjusted for sales, usage, or reporting likelihood.",
        f"- **{singleton_rows:,}** groups with one report were not included in the K-Means fit because they cannot show a repeated-report pattern. They were not deleted; see `{assignments_path}` for their status.",
        "- Manufacturer/model values can be noisy or reused, and the retrospective export cannot prove that each candidate group is one real-world product.",
        "",
        "## Interview-friendly summary",
        "",
        "“K-Means grouped repeated manufacturer–model candidate records using report counts, timing variation, injury proportions, and narrative keyword proportions. The larger cluster has more reports spread over a longer observed span; the smaller cluster has reports more concentrated in time. These are complaint-pattern groups only—not confirmed defective products.”",
        "",
        "Inputs reviewed:",
        f"- Model: `{model_path}`.",
        f"- Assignments: `{assignments_path}`.",
        f"- Original numeric features: `{features_path}`.",
        "",
    ]
    report_path.write_text("\n".join(text), encoding="utf-8")


def interpret_saved_clusters(
    *,
    model_path: Path = DEFAULT_MODEL,
    assignments_path: Path = DEFAULT_ASSIGNMENTS,
    features_path: Path = DEFAULT_FEATURES,
    report_path: Path = DEFAULT_REPORT,
    figures_dir: Path = DEFAULT_FIGURES,
) -> dict[str, Any]:
    """Create new cluster summaries and figures without touching model outputs."""
    paths = [Path(path) for path in (report_path, figures_dir)]
    report_path, figures_dir = paths
    figure_paths = [figures_dir / name for name in OUTPUT_FIGURES]
    outputs = [report_path, *figure_paths]
    existing = [path for path in outputs if path.exists()]
    if existing:
        raise FileExistsError(
            "Refusing to overwrite cluster interpretation outputs: "
            + ", ".join(str(path) for path in existing)
        )
    model, joined = _read_inputs(
        Path(model_path), Path(assignments_path), Path(features_path)
    )
    summary = summarize_clusters(joined)
    status_counts = joined["clustering_status"].value_counts().to_dict()
    clustered_rows = int(joined["cluster"].notna().sum())
    singleton_rows = int(
        status_counts.get("excluded_single_report_candidate_group", 0)
    )
    if clustered_rows + singleton_rows != len(joined):
        raise ValueError("Some assignment rows have no cluster or exclusion status.")

    figures_dir.mkdir(parents=True, exist_ok=True)
    _plot_sizes(summary, singleton_rows, figure_paths[0])
    _plot_counts(summary, figure_paths[1])
    _plot_proportions(summary, figure_paths[2])
    _write_report(
        report_path,
        summary,
        assignment_rows=len(joined),
        clustered_rows=clustered_rows,
        singleton_rows=singleton_rows,
        model_path=Path(model_path),
        assignments_path=Path(assignments_path),
        features_path=Path(features_path),
    )
    LOGGER.info(
        "Wrote interpretation report for K=%s: %s repeated groups; %s singleton groups excluded from fitting.",
        model["selected_k"],
        f"{clustered_rows:,}",
        f"{singleton_rows:,}",
    )
    return {
        "summary": summary,
        "assignment_rows": len(joined),
        "clustered_rows": clustered_rows,
        "singleton_rows": singleton_rows,
        "report_path": str(report_path),
        "figure_paths": [str(path) for path in figure_paths],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--assignments", type=Path, default=DEFAULT_ASSIGNMENTS)
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES)
    arguments = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        result = interpret_saved_clusters(
            model_path=arguments.model,
            assignments_path=arguments.assignments,
            features_path=arguments.features,
            report_path=arguments.report,
            figures_dir=arguments.figures_dir,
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
    LOGGER.info("Cluster interpretation report saved to %s", result["report_path"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
