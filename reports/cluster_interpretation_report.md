# K-Means Cluster Interpretation

## What was analyzed

- Loaded the saved K-Means model, saved cluster assignments, and original (unscaled) product clustering features. No model was fitted or changed.
- Saved model reports **K=2** and requires at least two reports per candidate group for clustering.
- Verified a one-to-one match between **43,827** assignment rows and original feature rows.
- K-Means assigned **2,161** repeated-report manufacturer+model candidate groups. The other **41,666** single-report groups remain in the assignment file with an explicit not-clustered status.
- These are candidate groups made from normalized manufacturer and model text. They are not confirmed product identities.

## Cluster sizes and original feature averages

The table uses the original feature values, not the standardized values given to K-Means. Proportions are between 0 and 1.

| cluster | candidate_groups | mean_total_reports | median_total_reports | mean_monthly_count | median_monthly_count | mean_monthly_variability | mean_injury_proportion | mean_fire_keyword_proportion | mean_overheating_keyword_proportion | share_of_clustered_groups |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 1,966 | 2.894 | 2 | 0.165 | 0.098 | 0.322 | 0.203 | 0.464 | 0.042 | 0.910 |
| 1 | 195 | 2.226 | 2 | 1.721 | 2 | 0.003 | 0.263 | 0.388 | 0.058 | 0.090 |

![Cluster sizes](figures/cluster_interpretation_sizes.png)

![Complaint count comparison](figures/cluster_interpretation_counts.png)

![Injury and keyword proportions](figures/cluster_interpretation_proportions.png)

## Plain-English interpretation

- **Cluster 0 — 1,966 groups (91.0% of clustered groups):** these groups average 2.89 reports in total (median 2). Their mean monthly count over the observed span is 0.165, with mean monthly variation 0.322. In these reports, the mean injury proportion is 20.3%, fire-keyword proportion 46.4%, and overheating-keyword proportion 4.2%. This is the larger, mostly lower-frequency / more spread-over-time complaint-pattern group.
- **Cluster 1 — 195 groups (9.0% of clustered groups):** these groups average 2.23 reports in total (median 2). Their mean monthly count over the observed span is 1.721, with mean monthly variation 0.003. The mean injury proportion is 26.3%, fire-keyword proportion 38.8%, and overheating-keyword proportion 5.8%. This is the smaller group with reports more concentrated within its observed time span.

The monthly average and variation describe each candidate group from its first to last observed report month, with intervening zero-report months counted. They are retrospective summaries, not live rates or forecasts. Both groups have low median total counts, so avoid over-interpreting their difference.

## Important cautions

- A cluster is a mathematical grouping of complaint-pattern features. Neither cluster means a product is defective, dangerous, recalled, or safe.
- Injury proportions are based on reports with known injury status. Fire and overheating proportions come from narrative keyword indicators and are not verified hazard labels.
- Reports are self-selected and are not adjusted for sales, usage, or reporting likelihood.
- **41,666** groups with one report were not included in the K-Means fit because they cannot show a repeated-report pattern. They were not deleted; see `C:\Users\Windows\Downloads\Supplychain\emerging-product-defect\data\processed\product_cluster_assignments.csv` for their status.
- Manufacturer/model values can be noisy or reused, and the retrospective export cannot prove that each candidate group is one real-world product.

## Interview-friendly summary

“K-Means grouped repeated manufacturer–model candidate records using report counts, timing variation, injury proportions, and narrative keyword proportions. The larger cluster has more reports spread over a longer observed span; the smaller cluster has reports more concentrated in time. These are complaint-pattern groups only—not confirmed defective products.”

Inputs reviewed:
- Model: `C:\Users\Windows\Downloads\Supplychain\emerging-product-defect\models\clustering\product_kmeans.joblib`.
- Assignments: `C:\Users\Windows\Downloads\Supplychain\emerging-product-defect\data\processed\product_cluster_assignments.csv`.
- Original numeric features: `C:\Users\Windows\Downloads\Supplychain\emerging-product-defect\data\processed\product_clustering_features.csv`.
