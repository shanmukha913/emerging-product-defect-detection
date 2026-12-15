"""Beginner-friendly Streamlit dashboard for the completed project outputs."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
INCIDENTS_PATH = PROJECT_ROOT / "data" / "processed" / "cleaned_incidents.csv"
CLUSTER_ASSIGNMENTS_PATH = (
    PROJECT_ROOT / "data" / "processed" / "product_cluster_assignments.csv"
)
CLUSTER_PROFILES_PATH = PROJECT_ROOT / "reports" / "kmeans_cluster_profiles.csv"
FORECAST_COMPARISON_PATH = PROJECT_ROOT / "reports" / "gradient_boosting_comparison.csv"
FORECAST_PLOT_PATH = (
    PROJECT_ROOT / "reports" / "figures" / "gradient_boosting_actual_vs_predicted.png"
)
EARLY_WARNING_PATH = PROJECT_ROOT / "data" / "processed" / "early_warning_results.csv"
CLUSTER_INTERPRETATION_PATH = PROJECT_ROOT / "reports" / "cluster_interpretation_report.md"
FORECAST_REPORT_PATH = (
    PROJECT_ROOT / "reports" / "gradient_boosting_evaluation_report.md"
)

ALERT_STATUSES = (
    "Normal",
    "Investigation alert",
    "Insufficient history",
    "Not evaluated",
)
NAVY = "#163B65"
ROYAL_BLUE = "#2563EB"
SOFT_BLUE = "#EAF3FF"
GREEN = "#16845B"
ORANGE = "#D99022"
LIGHT_GREY = "#F5F7FA"


def apply_styles() -> None:
    """Apply one compact color theme without changing the dashboard layout."""
    st.markdown(
        f"""
        <style>
        .stApp, [data-testid="stAppViewContainer"] {{
            background-color: {LIGHT_GREY};
        }}
        [data-testid="stHeader"] {{
            background: transparent;
        }}
        [data-testid="stSidebar"] {{
            background-color: {NAVY};
            border-right: 1px solid #D7E1EE;
        }}
        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] span {{
            color: #FFFFFF;
        }}
        [data-testid="stSidebar"] [role="radiogroup"] label {{
            border-radius: 8px;
        }}
        [data-testid="stSidebar"] input[type="radio"] {{
            accent-color: {ROYAL_BLUE} !important;
        }}
        [data-testid="stSidebar"] label[data-testid="stRadioOption"][data-selected="true"]
        > div > div > div {{
            background-color: {ROYAL_BLUE} !important;
            border-color: {ROYAL_BLUE} !important;
        }}
        h1, h2, h3 {{
            color: {NAVY} !important;
        }}
        [data-testid="stCaptionContainer"] p {{
            color: #52657A;
        }}
        [data-testid="stMetric"] {{
            background: #FFFFFF;
            border: 1px solid #DCE5F0;
            border-left: 4px solid {ROYAL_BLUE};
            border-radius: 10px;
            padding: 12px 14px;
        }}
        [data-testid="stMetricLabel"] p {{
            color: {NAVY};
            font-weight: 600;
        }}
        [data-testid="stMetricValue"] {{
            color: {NAVY};
        }}
        .st-key-early_warning_status_metrics [data-testid="stHorizontalBlock"]
        > [data-testid="stColumn"]:nth-child(1) [data-testid="stMetric"] {{
            border-left-color: {GREEN};
        }}
        .st-key-early_warning_status_metrics [data-testid="stHorizontalBlock"]
        > [data-testid="stColumn"]:nth-child(2) [data-testid="stMetric"] {{
            border-left-color: {ORANGE};
        }}
        [data-testid="stAlert"] {{
            background-color: {SOFT_BLUE};
            border-left: 4px solid {ROYAL_BLUE};
            border-radius: 8px;
        }}
        [data-testid="stDataFrame"] {{
            background: #FFFFFF;
            border: 1px solid #DCE5F0;
            border-radius: 8px;
        }}
        [data-testid="stExpander"] {{
            background: #FFFFFF;
            border: 1px solid #DCE5F0;
            border-radius: 8px;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner="Loading incident report data...")
def load_incidents(path: str) -> pd.DataFrame:
    """Load only the cleaned fields used in the complaint analysis section."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Cleaned incident data was not found: {file_path}")
    try:
        frame = pd.read_csv(
            file_path,
            usecols=["product_category", "report_date"],
            low_memory=False,
        )
    except (OSError, UnicodeError, pd.errors.ParserError, ValueError) as error:
        raise ValueError(f"Could not read the cleaned incident data: {error}") from error

    frame["report_date"] = pd.to_datetime(frame["report_date"], errors="coerce")
    return frame


@st.cache_data(show_spinner=False)
def load_table(path: str, required_columns: Sequence[str]) -> pd.DataFrame:
    """Load a dashboard CSV and validate that its expected fields are present."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Required dashboard data was not found: {file_path}")
    try:
        frame = pd.read_csv(file_path, low_memory=False)
    except (OSError, UnicodeError, pd.errors.ParserError) as error:
        raise ValueError(f"Could not read {file_path.name}: {error}") from error

    missing_columns = sorted(set(required_columns).difference(frame.columns))
    if missing_columns:
        raise ValueError(
            f"{file_path.name} is missing required columns: {', '.join(missing_columns)}"
        )
    return frame


def show_data_error(label: str, error: Exception) -> None:
    """Explain unavailable or invalid input without stopping other sections."""
    st.warning(f"{label} is unavailable: {error}")


def render_overview() -> None:
    st.title("Emerging Product Defect Detection and Early Warning System")
    st.subheader("Project overview")
    st.write(
        "This project studies public consumer complaints to find unusual patterns "
        "that may deserve a closer look. Complaint reports can help reviewers notice "
        "changes in what people report, but they do not prove that a product is faulty."
    )
    st.write(
        "The dashboard uses data analysis to summarize reports over time and by "
        "category. Machine learning means a computer learns patterns from past data. "
        "Earlier experiments here grouped similar report patterns and compared "
        "category forecasts with simple averages. They do not make safety decisions."
    )
    st.info(
        "Use these results to decide what may need human review. They do not confirm "
        "a defect, show that a product is safe, or predict a recall."
    )

    st.subheader("Important limitations")
    st.markdown(
        """
        - A complaint is one person's report. It does not prove that a product is defective.
        - Counts are not defect rates. Product sales and usage data are not available.
        - Reports are voluntary, so this data may not represent every product or incident.
        - Manufacturer and model names may be incomplete or reused. A product group may not be one verified product.
        - Fire and overheating words come from report text. They are not confirmed hazard labels.
        - Gradient Boosting did not outperform the best simple historical-average baseline in the saved test.
        - An alert means a category's report count was unusual and may need review. It does not confirm a defect or predict a recall.
        - The data is a saved historical snapshot. It cannot guarantee that an alert would have been available in real time.
        """
    )
    st.caption(
        "The dashboard reads saved files only. It does not train models or change "
        "previous results."
    )


def render_complaint_analysis() -> None:
    st.header("Complaint Analysis")
    st.caption(
        "This section counts reports in the cleaned public dataset. A high count does "
        "not mean a product is more dangerous."
    )
    try:
        incidents = load_incidents(str(INCIDENTS_PATH))
    except (FileNotFoundError, ValueError) as error:
        show_data_error("Cleaned incident data", error)
        return

    invalid_dates = int(incidents["report_date"].isna().sum())
    valid_dates = incidents.loc[incidents["report_date"].notna()]
    category_count = int(incidents["product_category"].nunique(dropna=True))
    first_date = valid_dates["report_date"].min() if not valid_dates.empty else pd.NaT
    last_date = valid_dates["report_date"].max() if not valid_dates.empty else pd.NaT

    metric_a, metric_b, metric_c = st.columns(3)
    metric_a.metric(
        "Reports in the dataset",
        f"{len(incidents):,}",
        help="Each row is a public complaint report, not a confirmed defect.",
    )
    metric_b.metric(
        "Product categories",
        f"{category_count:,}",
        help="Number of different recorded product categories.",
    )
    metric_c.metric(
        "Report Date coverage",
        (
            f"{first_date:%Y-%m} to {last_date:%Y-%m}"
            if pd.notna(first_date) and pd.notna(last_date)
            else "Unavailable"
        ),
        help="Earliest and latest Report Date in this file. This may not be when an issue began.",
    )

    if invalid_dates:
        st.warning(
            f"{invalid_dates:,} reports have a missing or unreadable Report Date. "
            "They are left out of the monthly chart."
        )

    if valid_dates.empty:
        st.info("There are no readable Report Dates to show in the monthly chart.")
    else:
        monthly_counts = (
            valid_dates.assign(month=valid_dates["report_date"].dt.to_period("M"))
            .groupby("month")
            .size()
            .rename("report_count")
            .to_frame()
        )
        monthly_counts.index = monthly_counts.index.to_timestamp()
        st.subheader("Monthly report counts")
        st.line_chart(monthly_counts, color=ROYAL_BLUE)
        st.caption(
            "Each point shows reports by Report Date month. Months with no report rows "
            "are not filled in as zero."
        )

        with st.expander("View monthly counts"):
            monthly_table = monthly_counts.reset_index(names="report_month")
            monthly_table["report_month"] = monthly_table["report_month"].dt.strftime(
                "%Y-%m"
            )
            st.dataframe(monthly_table, hide_index=True, width="stretch")

    category_counts = (
        incidents["product_category"]
        .fillna("Missing category")
        .value_counts()
        .rename_axis("product_category")
        .rename("report_count")
        .sort_values(ascending=False)
    )
    st.subheader("Reports by product category")
    st.bar_chart(category_counts, color=ROYAL_BLUE)
    st.caption(
        "Bars compare the number of reports in each category. They do not show product "
        "risk or defect rates."
    )
    st.dataframe(
        category_counts.rename_axis("product_category")
        .reset_index()
        .sort_values("report_count", ascending=False),
        hide_index=True,
        width="stretch",
    )


def render_clustering() -> None:
    st.header("Product Complaint Pattern Clustering")
    st.caption(
        "K-Means grouped product candidates with similar report patterns. A group is "
        "not proof that products are defective or safe."
    )
    try:
        assignments = load_table(
            str(CLUSTER_ASSIGNMENTS_PATH),
            ("product_key_candidate", "cluster", "clustering_status"),
        )
    except (FileNotFoundError, ValueError) as error:
        show_data_error("K-Means cluster assignments", error)
        return

    cluster_values = pd.to_numeric(assignments["cluster"], errors="coerce")
    clustered_counts = (
        cluster_values.dropna().astype(int).value_counts().sort_index()
    )
    singleton_count = int(
        assignments["clustering_status"]
        .eq("excluded_single_report_candidate_group")
        .sum()
    )
    other_unclustered = int(
        (cluster_values.isna() & ~assignments["clustering_status"].eq(
            "excluded_single_report_candidate_group"
        )).sum()
    )

    metrics = st.columns(3)
    metrics[0].metric(
        "Candidate product groups",
        f"{len(assignments):,}",
        help="Groups based on manufacturer and model text; identity is not verified.",
    )
    metrics[1].metric(
        "Repeated-report groups clustered",
        f"{int(clustered_counts.sum()):,}",
        help="Groups with at least two reports that were included in K-Means.",
    )
    metrics[2].metric(
        "Single-report groups not clustered",
        f"{singleton_count:,}",
        help="These groups remain in the file but were not used to fit K-Means.",
    )
    if other_unclustered:
        st.caption(
            f"Other groups with a different not-clustered status: {other_unclustered:,}."
        )

    st.subheader("Candidate groups assigned to each cluster")
    cluster_table = clustered_counts.rename_axis("cluster").rename(
        "candidate_group_count"
    )
    if not cluster_table.empty:
        st.bar_chart(cluster_table, color=ROYAL_BLUE)
        st.caption(
            "Each bar counts candidate groups assigned to a cluster. Single-report "
            "groups are not included in these bars."
        )
        st.dataframe(
            cluster_table.rename_axis("Cluster")
            .reset_index()
            .rename(columns={"candidate_group_count": "Candidate groups"}),
            hide_index=True,
            width="stretch",
        )
    else:
        st.info("There are no cluster assignments in the saved file.")

    profiles = None
    try:
        profiles = load_table(
            str(CLUSTER_PROFILES_PATH),
            (
                "cluster",
                "candidate_group_count",
                "total_complaint_count_mean",
                "average_monthly_complaint_count_mean",
                "monthly_complaint_count_std_mean",
                "injury_report_proportion_known_mean",
                "fire_related_report_proportion_mean",
                "overheating_related_report_proportion_mean",
            ),
        )
        profile_columns = {
            "cluster": "Cluster",
            "candidate_group_count": "Candidate groups",
            "total_complaint_count_mean": "Average total reports",
            "average_monthly_complaint_count_mean": "Average reports per month",
            "monthly_complaint_count_std_mean": "Month-to-month change",
            "injury_report_proportion_known_mean": "Reports marked with injury",
            "fire_related_report_proportion_mean": "Reports with fire keywords",
            "overheating_related_report_proportion_mean": (
                "Reports with overheating keywords"
            ),
        }
        profile_view = profiles[list(profile_columns)].rename(
            columns=profile_columns
        )
        st.subheader("How the two clusters differ")
        st.caption(
            "The first three values summarize report counts. The last three show the "
            "share of reports with each recorded indicator; keywords are not verified hazards."
        )
        st.dataframe(
            profile_view.style.format(
                {
                    "Average total reports": "{:.2f}",
                    "Average reports per month": "{:.2f}",
                    "Month-to-month change": "{:.2f}",
                    "Reports marked with injury": "{:.1%}",
                    "Reports with fire keywords": "{:.1%}",
                    "Reports with overheating keywords": "{:.1%}",
                }
            ),
            hide_index=True,
            width="stretch",
        )
    except (FileNotFoundError, ValueError) as error:
        show_data_error("Saved cluster profile summary", error)

    if CLUSTER_INTERPRETATION_PATH.is_file():
        try:
            interpretation = CLUSTER_INTERPRETATION_PATH.read_text(encoding="utf-8")
            section_start = "## Plain-English interpretation"
            plain_english = interpretation.split(section_start, 1)
            if len(plain_english) == 2:
                with st.expander("Saved cluster interpretation"):
                    if profiles is not None and {0, 1}.issubset(
                        set(pd.to_numeric(profiles["cluster"], errors="coerce").dropna())
                    ):
                        profile_rows = profiles.assign(
                            cluster=pd.to_numeric(
                                profiles["cluster"], errors="coerce"
                            )
                        ).set_index("cluster")
                        cluster_zero = profile_rows.loc[0]
                        cluster_one = profile_rows.loc[1]
                        st.markdown(
                            f"**Cluster 0** has {int(cluster_zero['candidate_group_count']):,} "
                            f"groups. They average "
                            f"{cluster_zero['average_monthly_complaint_count_mean']:.2f} "
                            "reports per month across their observed periods."
                        )
                        st.markdown(
                            f"**Cluster 1** has {int(cluster_one['candidate_group_count']):,} "
                            f"groups. Their reports are more concentrated in time, with "
                            f"{cluster_one['average_monthly_complaint_count_mean']:.2f} "
                            "reports per month on average."
                        )
                        st.caption(
                            "These are report patterns in the saved data, not evidence "
                            "that a product is defective."
                        )
                    else:
                        st.markdown(
                            "The saved report compares how often each cluster had "
                            "reports and how those reports were spread over time. "
                            "These differences describe reports only, not product safety."
                        )
            else:
                st.warning(
                    "The saved cluster report does not contain its expected "
                    "plain-English interpretation section."
                )
        except (OSError, UnicodeError) as error:
            show_data_error("Saved cluster interpretation report", error)
    else:
        st.warning("The saved cluster interpretation report is unavailable.")
    st.caption(
        "Singleton groups had one report each, so they were not fitted into K-Means; "
        "they remain listed as not clustered. Cluster labels are not safety labels."
    )


def render_forecasting() -> None:
    st.header("Category Complaint Forecasting")
    st.caption(
        "This is an experiment on past category report counts. It is not a live "
        "forecast and does not predict recalls."
    )
    try:
        comparison = load_table(
            str(FORECAST_COMPARISON_PATH),
            ("model", "test_rows", "test_feature_month_start", "test_feature_month_end", "mae", "rmse", "r2"),
        )
    except (FileNotFoundError, ValueError) as error:
        show_data_error("Gradient Boosting comparison results", error)
        return

    display_columns = [
        "model",
        "test_rows",
        "test_feature_month_start",
        "test_feature_month_end",
        "mae",
        "rmse",
        "r2",
    ]
    st.subheader("Past test results")
    model_names = {
        "gradient_boosting": "Gradient Boosting",
        "random_forest": "Random Forest",
        "previous_3_month_average": "3-month average",
        "previous_6_month_average": "6-month average",
        "previous_12_month_average": "12-month average",
    }
    comparison_view = comparison[display_columns].copy()
    comparison_view["model"] = comparison_view["model"].map(model_names).fillna(
        comparison_view["model"]
    )
    comparison_view = comparison_view.rename(
        columns={
            "model": "Model",
            "test_rows": "Test examples",
            "test_feature_month_start": "First month tested",
            "test_feature_month_end": "Last month tested",
            "mae": "MAE",
            "rmse": "RMSE",
            "r2": "R²",
        }
    ).sort_values("MAE")
    st.dataframe(
        comparison_view,
        hide_index=True,
        width="stretch",
        column_config={
            "MAE": st.column_config.NumberColumn("MAE", format="%.3f"),
            "RMSE": st.column_config.NumberColumn("RMSE", format="%.3f"),
            "R²": st.column_config.NumberColumn("R²", format="%.3f"),
        },
    )
    st.caption(
        "Every row uses the same past test period. MAE is the average prediction "
        "error; RMSE gives larger errors more weight. Lower errors are better. R² "
        "compares the predictions with a simple average reference."
    )

    gradient_rows = comparison.loc[comparison["model"].eq("gradient_boosting")]
    baseline_rows = comparison.loc[
        comparison["model"].isin(
            (
                "previous_3_month_average",
                "previous_6_month_average",
                "previous_12_month_average",
            )
        )
    ]
    if not gradient_rows.empty and not baseline_rows.empty:
        gradient_mae = float(gradient_rows.iloc[0]["mae"])
        best_baseline = baseline_rows.sort_values("mae").iloc[0]
        st.info(
            f"Gradient Boosting was off by {gradient_mae:.3f} reports on average. "
            f"The best simple baseline, **{model_names.get(best_baseline['model'], best_baseline['model'])}**, "
            f"was off by {float(best_baseline['mae']):.3f}. The baseline did better."
        )
    else:
        st.warning(
            "A Gradient Boosting result or a simple-average result is missing, so "
            "this comparison cannot be made."
        )

    if FORECAST_PLOT_PATH.is_file():
        st.image(
            str(FORECAST_PLOT_PATH),
            caption="Past test counts compared with the saved model's estimates. This is not a live forecast.",
            width="stretch",
        )
    else:
        st.warning("The saved forecast comparison chart is not available.")

    if FORECAST_REPORT_PATH.is_file():
        st.caption("The saved report has more detail about the test period and limits.")
    else:
        st.warning("The saved forecast report is not available.")
    st.info(
        "A file with one prediction for every test example was not saved. This page "
        "shows the saved score table and chart instead."
    )


def render_early_warning() -> None:
    st.header("Early-Warning Alerts")
    st.caption(
        "An alert means a category had more reports than usual. A person should review "
        "it; it does not confirm a defect or predict a recall."
    )
    required = (
        "product_category",
        "month",
        "monthly_report_count",
        "investigation_threshold",
        "alert_level",
        "assessment_reason",
    )
    try:
        results = load_table(str(EARLY_WARNING_PATH), required)
    except (FileNotFoundError, ValueError) as error:
        show_data_error("Early-warning results", error)
        return

    status_counts = (
        results["alert_level"]
        .value_counts()
        .reindex(ALERT_STATUSES, fill_value=0)
        .rename_axis("alert_level")
        .rename("category_month_count")
    )
    with st.container(key="early_warning_status_metrics"):
        status_columns = st.columns(4)
        for column, status in zip(status_columns, ALERT_STATUSES):
            label = status
            help_text = "This category-month did not cross the alert threshold."
            if status == "Normal":
                label = f":green[{status}]"
            elif status == "Investigation alert":
                label = f":orange[{status}]"
                help_text = "The report count was higher than the historical threshold."
            elif status == "Insufficient history":
                help_text = "There were not enough complete months for a comparison."
            elif status == "Not evaluated":
                label = f":blue[{status}]"
                help_text = "This category-month could not be assessed."
            column.metric(
                label,
                f"{int(status_counts[status]):,}",
                help=help_text,
            )

    st.bar_chart(status_counts, color=ROYAL_BLUE)
    st.caption(
        "This chart counts category-month results in each status. It does not count "
        "confirmed product problems."
    )

    alerts = results.loc[results["alert_level"].eq("Investigation alert")].copy()
    st.subheader("Past investigation alerts")
    if alerts.empty:
        st.info("There are no past investigation alerts in this file.")
    else:
        alerts = alerts.sort_values(["month", "product_category"], ascending=[False, True])
        alert_view = alerts[
            [
                "product_category",
                "month",
                "monthly_report_count",
                "investigation_threshold",
                "assessment_reason",
            ]
        ].rename(
            columns={
                "product_category": "Category",
                "month": "Month",
                "monthly_report_count": "Reports this month",
                "investigation_threshold": "Historical threshold",
                "assessment_reason": "Why it was flagged",
            }
        )
        alert_view["Why it was flagged"] = (
            "Report count was higher than this category's recent threshold. Review it."
        )
        st.dataframe(
            alert_view,
            hide_index=True,
            width="stretch",
            column_config={
                "Reports this month": st.column_config.NumberColumn(
                    "Reports this month", format="%d"
                ),
                "investigation_threshold": st.column_config.NumberColumn(
                    "Historical threshold", format="%.3f"
                ),
            },
        )
        st.caption(
            "The threshold is the recent average plus two times the recent variation. "
            "It uses the six previous complete months, not the current month."
        )

    st.subheader("Assessment details")
    selected_statuses = st.multiselect(
        "Choose statuses to show",
        options=list(ALERT_STATUSES),
        default=list(ALERT_STATUSES),
    )
    filtered = results.loc[results["alert_level"].isin(selected_statuses)].copy()
    filtered = filtered.sort_values(["month", "product_category"], ascending=[False, True])
    display_columns = [
        "product_category",
        "month",
        "monthly_report_count",
        "investigation_threshold",
        "alert_level",
        "assessment_reason",
    ]
    assessment_view = filtered[display_columns].rename(
        columns={
            "product_category": "Category",
            "month": "Month",
            "monthly_report_count": "Reports this month",
            "investigation_threshold": "Historical threshold",
            "alert_level": "Status",
            "assessment_reason": "Why this status",
        }
    )
    assessment_view["Why this status"] = filtered["alert_level"].map(
        {
            "Normal": "The report count was not above its threshold.",
            "Investigation alert": (
                "The report count was higher than its recent threshold. Review it."
            ),
            "Insufficient history": (
                "There were not six complete months with report counts to compare."
            ),
            "Not evaluated": (
                "The month was incomplete, or reports were not available by the cutoff."
            ),
        }
    )
    st.dataframe(
        assessment_view,
        hide_index=True,
        width="stretch",
        column_config={
            "Reports this month": st.column_config.NumberColumn(
                "Reports this month (blank means unknown)", format="%d"
            ),
            "investigation_threshold": st.column_config.NumberColumn(
                "Historical threshold", format="%.3f"
            ),
        },
    )
    st.caption(
        "Blank report counts mean the value was not available; they are not zero. "
        "Publication Date helps estimate what was available by then, but this saved "
        "snapshot cannot show exactly what people could see at the time."
    )


def main() -> None:
    st.set_page_config(
        page_title="Product Complaint Early Warning",
        page_icon="📊",
        layout="wide",
    )
    apply_styles()
    st.sidebar.title("Project Dashboard")
    section = st.sidebar.radio(
        "Navigate",
        (
            "Project Overview",
            "Complaint Analysis",
            "Product Complaint Pattern Clustering",
            "Category Complaint Forecasting",
            "Early-Warning Alerts",
        ),
    )
    st.sidebar.caption(
        "Public report patterns for review, not safety decisions."
    )

    sections = {
        "Project Overview": render_overview,
        "Complaint Analysis": render_complaint_analysis,
        "Product Complaint Pattern Clustering": render_clustering,
        "Category Complaint Forecasting": render_forecasting,
        "Early-Warning Alerts": render_early_warning,
    }
    sections[section]()


if __name__ == "__main__":
    main()
