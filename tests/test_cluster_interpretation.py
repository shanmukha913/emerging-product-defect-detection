import pandas as pd

from src.interpret_clusters import summarize_clusters


def test_cluster_summary_uses_original_values_and_excludes_singletons():
    rows = pd.DataFrame(
        {
            "product_key_candidate": ["a", "b", "d", "c"],
            "cluster": [0, 0, 1, pd.NA],
            "clustering_status": [
                "clustered_repeated_candidate_group",
                "clustered_repeated_candidate_group",
                "clustered_repeated_candidate_group",
                "excluded_single_report_candidate_group",
            ],
            "total_complaint_count": [2, 4, 2, 1],
            "average_monthly_complaint_count": [0.2, 0.4, 2.0, 1.0],
            "monthly_complaint_count_std": [0.3, 0.5, 0.0, 0.0],
            "injury_report_proportion_known": [0.1, 0.3, 0.2, 0.0],
            "fire_related_report_proportion": [0.4, 0.6, 0.1, 0.0],
            "overheating_related_report_proportion": [0.0, 0.2, 0.1, 0.0],
        }
    )

    summary = summarize_clusters(rows)

    assert summary.loc[summary["cluster"].eq(0), "candidate_group_count"].item() == 2
    assert summary.loc[summary["cluster"].eq(0), "total_complaint_count_mean"].item() == 3
