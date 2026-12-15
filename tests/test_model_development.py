import numpy as np
import pandas as pd

from src.clustering import (
    NUMERIC_FEATURES,
    run_clustering,
    transform_numeric_features,
)
from src.regression import (
    NUMERIC_FEATURES as REGRESSION_FEATURES,
    chronological_month_splits,
    _design_matrix,
)


def _category_panel() -> pd.DataFrame:
    months = pd.period_range("2020-01", periods=20, freq="M")
    rows = []
    for category_index, category in enumerate(("Kitchen", "Baby")):
        for month_index, month in enumerate(months):
            row = {
                "product_category": category,
                "feature_month": month,
                "target_month": month + 1,
                "next_month_complaint_count": category_index + month_index,
            }
            row.update({column: float(month_index + 1) for column in REGRESSION_FEATURES})
            rows.append(row)
    return pd.DataFrame(rows)


def test_regression_splits_on_shared_chronological_months_and_excludes_identifiers():
    frame = _category_panel()
    frame["product_key_candidate"] = "not-a-model-input"

    train, validation, test, info = chronological_month_splits(frame)
    assert train["feature_month"].max() < validation["feature_month"].min()
    assert validation["feature_month"].max() < test["feature_month"].min()
    assert set(train["feature_month"]).isdisjoint(validation["feature_month"])
    assert set(validation["feature_month"]).isdisjoint(test["feature_month"])
    assert info["dropped_missing_predictor_or_target_rows"] == 0
    design = _design_matrix(train)
    assert "product_key_candidate" not in design
    assert set(REGRESSION_FEATURES).issubset(design.columns)


def test_clustering_transform_uses_six_numeric_features_and_log1p_counts():
    frame = pd.DataFrame(
        {
            "product_key_candidate": ["maker||a", "maker||b"],
            "manufacturer_normalized": ["maker", "maker"],
            "model_normalized": ["a", "b"],
            "total_complaint_count": [0, 3],
            "average_monthly_complaint_count": [0.0, 1.5],
            "monthly_complaint_count_std": [0.0, 0.5],
            "injury_report_proportion_known": [0.0, 0.5],
            "fire_related_report_proportion": [0.0, 0.25],
            "overheating_related_report_proportion": [0.0, 0.1],
        }
    )
    transformed, scaler = transform_numeric_features(frame)
    assert transformed.shape == (2, len(NUMERIC_FEATURES))
    assert np.isfinite(transformed).all()
    assert hasattr(scaler, "mean_")


def test_clustering_retains_single_report_groups_with_explicit_status(tmp_path):
    repeated = []
    for index in range(12):
        repeated.append(
            {
                "product_key_candidate": f"maker||model-{index}",
                "manufacturer_normalized": "maker",
                "model_normalized": f"model-{index}",
                "total_complaint_count": index + 2,
                "average_monthly_complaint_count": (index + 2) / 4,
                "monthly_complaint_count_std": index / 10,
                "injury_report_proportion_known": index / 12,
                "fire_related_report_proportion": (12 - index) / 12,
                "overheating_related_report_proportion": (index % 4) / 4,
            }
        )
    repeated.append(
        {
            "product_key_candidate": "maker||single",
            "manufacturer_normalized": "maker",
            "model_normalized": "single",
            "total_complaint_count": 1,
            "average_monthly_complaint_count": 1.0,
            "monthly_complaint_count_std": 0.0,
            "injury_report_proportion_known": 0.0,
            "fire_related_report_proportion": 0.0,
            "overheating_related_report_proportion": 0.0,
        }
    )
    source = tmp_path / "products.csv"
    pd.DataFrame(repeated).to_csv(source, index=False)
    assignments = tmp_path / "assignments.csv"

    metrics = run_clustering(
        input_path=source,
        model_path=tmp_path / "model.joblib",
        assignments_path=assignments,
        diagnostics_path=tmp_path / "diagnostics.csv",
        profiles_path=tmp_path / "profiles.csv",
        figures_dir=tmp_path / "figures",
        k_values=(2, 3),
        silhouette_sample_size=10,
        n_init=2,
    )

    result = pd.read_csv(assignments)
    assert len(result) == len(repeated)
    singleton = result.loc[result["product_key_candidate"].eq("maker||single")].iloc[0]
    assert pd.isna(singleton["cluster"])
    assert singleton["clustering_status"] == "excluded_single_report_candidate_group"
    assert metrics["clustered_groups"] == 12
    assert metrics["single_report_groups_excluded_from_fit"] == 1
