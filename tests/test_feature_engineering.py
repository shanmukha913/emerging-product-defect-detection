import pandas as pd

from src.feature_engineering import build_feature_datasets


def _cleaned_rows() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "product_key_candidate": [
                "maker||model-1",
                "maker||model-1",
                "maker||model-1",
                "maker||model-1",
                "ambiguous||model-2",
            ],
            "product_identifier_status": [
                "candidate_only",
                "candidate_only",
                "candidate_only",
                "candidate_only",
                "ambiguous_candidate_key",
            ],
            "product_category": ["Kitchen", "Kitchen", "Kitchen", "Kitchen", "Kitchen"],
            "manufacturer_normalized": ["maker"] * 5,
            "model_normalized": ["model-1"] * 4 + ["model-2"],
            "report_date": pd.to_datetime(
                [
                    "2024-04-10",
                    "2024-05-10",
                    "2024-06-10",
                    "2024-07-10",
                    "2024-06-20",
                ]
            ),
            "publication_date": pd.to_datetime(
                [
                    "2024-05-05",
                    "2024-06-05",
                    "2024-06-15",
                    "2024-07-15",
                    "2024-06-25",
                ]
            ),
            "injury_reported": [True, False, True, False, False],
            "fire_related": [False, True, False, False, True],
            "overheating_related": [False, False, True, False, False],
        }
    )


def test_features_respect_publication_cutoff_and_future_target(tmp_path):
    processed = tmp_path / "data" / "processed"
    report = tmp_path / "reports" / "feature_engineering_report.md"
    metrics = build_feature_datasets(
        _cleaned_rows(),
        processed,
        report,
        context_reports=(),
    )

    product = pd.read_csv(processed / "product_month_features.csv")
    feature_row = product.loc[product["feature_month"].eq("2024-05")].iloc[0]
    assert feature_row["current_month_complaint_count_available"] == 0
    assert feature_row["complaint_count_previous_month"] == 1
    assert feature_row["next_month_complaint_count"] == 1
    assert pd.isna(feature_row["complaint_count_previous_3_months"])

    category = pd.read_csv(processed / "category_month_features.csv")
    category_row = category.loc[category["feature_month"].eq("2024-05")].iloc[0]
    assert category_row["next_month_complaint_count"] == 2
    assert product["product_key_candidate"].eq("maker||model-1").all()
    assert metrics["product_month"]["duplicate_group_month_rows"] == 0
    assert metrics["product_month"]["target_month_offset_valid"]
    assert report.is_file()


def test_clustering_outputs_are_scaled_numeric_and_keep_identifiers_as_metadata(
    tmp_path,
):
    processed = tmp_path / "processed"
    build_feature_datasets(
        _cleaned_rows(),
        processed,
        tmp_path / "report.md",
        context_reports=(),
    )

    clusters = pd.read_csv(processed / "product_clustering_features.csv")
    assert clusters["product_key_candidate"].tolist() == ["maker||model-1"]
    assert "total_complaint_count_scaled" in clusters.columns
    assert "Report No." not in clusters.columns
    assert clusters["injury_report_proportion_known"].iloc[0] == 2 / 3
