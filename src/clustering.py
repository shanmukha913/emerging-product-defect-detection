"""Fit and evaluate K-Means complaint-pattern clusters for product candidates."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import dump
from sklearn.cluster import KMeans
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "processed" / "product_clustering_features.csv"
DEFAULT_MODEL = PROJECT_ROOT / "models" / "clustering" / "product_kmeans.joblib"
DEFAULT_ASSIGNMENTS = (
    PROJECT_ROOT / "data" / "processed" / "product_cluster_assignments.csv"
)
DEFAULT_DIAGNOSTICS = PROJECT_ROOT / "reports" / "kmeans_k_diagnostics.csv"
DEFAULT_PROFILES = PROJECT_ROOT / "reports" / "kmeans_cluster_profiles.csv"
DEFAULT_FIGURES = PROJECT_ROOT / "reports" / "figures"
LOGGER = logging.getLogger(__name__)

IDENTIFIER_COLUMNS = (
    "product_key_candidate",
    "manufacturer_normalized",
    "model_normalized",
)
NUMERIC_FEATURES = (
    "total_complaint_count",
    "average_monthly_complaint_count",
    "monthly_complaint_count_std",
    "injury_report_proportion_known",
    "fire_related_report_proportion",
    "overheating_related_report_proportion",
)
COUNT_FEATURES = NUMERIC_FEATURES[:3]


def load_product_clustering_data(path: Path = DEFAULT_INPUT) -> pd.DataFrame:
    """Load prepared product-candidate summaries and check required values."""
    if not path.is_file():
        raise FileNotFoundError(f"Product clustering features not found: {path}")
    try:
        frame = pd.read_csv(path, low_memory=False)
    except (OSError, UnicodeError, pd.errors.ParserError) as error:
        raise RuntimeError(f"Could not read product clustering features: {error}") from error
    missing_columns = sorted(
        set((*IDENTIFIER_COLUMNS, *NUMERIC_FEATURES)).difference(frame.columns)
    )
    if missing_columns:
        raise ValueError(f"Product clustering dataset lacks columns: {missing_columns}")
    if frame.empty:
        raise ValueError("Product clustering dataset is empty.")
    if frame["product_key_candidate"].duplicated().any():
        raise ValueError("Duplicate candidate product identifiers found.")
    numeric = frame[list(NUMERIC_FEATURES)].apply(pd.to_numeric, errors="coerce")
    if numeric.isna().any().any():
        missing = numeric.isna().sum()
        raise ValueError(f"Missing K-Means features: {missing[missing.gt(0)].to_dict()}")
    values = numeric.to_numpy(dtype="float64")
    if not np.isfinite(values).all():
        raise ValueError("K-Means features contain infinite or non-finite values.")
    if (numeric[list(COUNT_FEATURES)] < 0).any().any():
        raise ValueError("Complaint-count features must be non-negative.")
    proportions = numeric[list(NUMERIC_FEATURES[3:])]
    if ((proportions < 0) | (proportions > 1)).any().any():
        raise ValueError("Proportion features must be in the range [0, 1].")
    frame[list(NUMERIC_FEATURES)] = numeric
    return frame


def transform_numeric_features(
    frame: pd.DataFrame, scaler: StandardScaler | None = None
) -> tuple[np.ndarray, StandardScaler]:
    """Log-compress raw counts, then fit/execute scaling on numeric features only."""
    raw = frame[list(NUMERIC_FEATURES)].to_numpy(dtype="float64", copy=True)
    if not np.isfinite(raw).all() or (raw[:, :3] < 0).any():
        raise ValueError("Count features must be finite and non-negative.")
    raw[:, :3] = np.log1p(raw[:, :3])
    fitted_scaler = scaler or StandardScaler()
    if scaler is None:
        transformed = fitted_scaler.fit_transform(raw)
    else:
        transformed = fitted_scaler.transform(raw)
    return transformed, fitted_scaler


def _cluster_profiles(
    frame: pd.DataFrame, labels: np.ndarray
) -> pd.DataFrame:
    original = frame[list(NUMERIC_FEATURES)].copy()
    original["cluster"] = labels
    means = original.groupby("cluster")[list(NUMERIC_FEATURES)].mean()
    medians = original.groupby("cluster")[list(NUMERIC_FEATURES)].median()
    sizes = original.groupby("cluster").size().rename("candidate_group_count")
    profile = pd.concat([sizes, means.add_suffix("_mean"), medians.add_suffix("_median")], axis=1)
    return profile.reset_index()


def _evaluate_k_values(
    matrix: np.ndarray,
    k_values: Sequence[int],
    *,
    silhouette_sample_size: int,
    n_init: int,
) -> tuple[pd.DataFrame, dict[int, KMeans]]:
    """Fit each requested K and calculate complementary internal diagnostics."""
    if len(matrix) < 3:
        raise ValueError("At least three product groups are required for K-Means.")
    valid_k_values = sorted(set(int(value) for value in k_values))
    if any(value < 2 or value >= len(matrix) for value in valid_k_values):
        raise ValueError(f"K values must be between 2 and n_rows - 1 ({len(matrix) - 1}).")
    rows = []
    fitted: dict[int, KMeans] = {}
    sample_size = min(int(silhouette_sample_size), len(matrix))
    for k in valid_k_values:
        LOGGER.info("Evaluating K=%s over %s product candidates.", k, f"{len(matrix):,}")
        model = KMeans(
            n_clusters=k,
            n_init=n_init,
            max_iter=300,
            random_state=42,
        )
        labels = model.fit_predict(matrix)
        if np.unique(labels).size < 2:
            raise RuntimeError(f"K-Means produced fewer than two clusters for K={k}.")
        score = silhouette_score(
            matrix,
            labels,
            sample_size=sample_size,
            random_state=42,
        )
        rows.append(
            {
                "k": k,
                "inertia": float(model.inertia_),
                "silhouette_sampled": float(score),
                "calinski_harabasz": float(calinski_harabasz_score(matrix, labels)),
                "davies_bouldin": float(davies_bouldin_score(matrix, labels)),
                "smallest_cluster_size": int(pd.Series(labels).value_counts().min()),
                "largest_cluster_size": int(pd.Series(labels).value_counts().max()),
            }
        )
        fitted[k] = model
    return pd.DataFrame(rows), fitted


def _plot_diagnostics(diagnostics: pd.DataFrame, path: Path) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(12, 8))
    metrics = (
        ("silhouette_sampled", "Silhouette (sampled; higher is better)"),
        ("calinski_harabasz", "Calinski–Harabasz (higher is better)"),
        ("davies_bouldin", "Davies–Bouldin (lower is better)"),
        ("inertia", "Inertia (lower; elbow heuristic)"),
    )
    for axis, (column, title) in zip(axes.flat, metrics):
        axis.plot(diagnostics["k"], diagnostics[column], marker="o")
        axis.set_xticks(diagnostics["k"])
        axis.set_title(title)
        axis.set_xlabel("K")
        axis.grid(alpha=0.25)
    figure.suptitle("K-Means model-selection diagnostics", y=1.02)
    figure.tight_layout()
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def _plot_profiles(profiles: pd.DataFrame, path: Path) -> None:
    mean_columns = [f"{column}_mean" for column in NUMERIC_FEATURES]
    values = profiles[mean_columns].to_numpy(dtype="float64")
    minima = values.min(axis=0)
    ranges = values.max(axis=0) - minima
    normalized = np.divide(
        values - minima,
        ranges,
        out=np.zeros_like(values),
        where=ranges != 0,
    )
    figure, axis = plt.subplots(figsize=(12, max(4, len(profiles) * 0.6)))
    image = axis.imshow(normalized, aspect="auto", cmap="viridis", vmin=0, vmax=1)
    axis.set_xticks(range(len(NUMERIC_FEATURES)))
    axis.set_xticklabels(NUMERIC_FEATURES, rotation=35, ha="right")
    axis.set_yticks(range(len(profiles)))
    axis.set_yticklabels(
        [
            f"Cluster {int(row.cluster)} (n={int(row.candidate_group_count):,})"
            for row in profiles.itertuples()
        ]
    )
    axis.set_title("Cluster feature means (color normalized per feature)")
    figure.colorbar(image, ax=axis, label="Within-feature relative mean (0–1)")
    figure.tight_layout()
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def run_clustering(
    *,
    input_path: Path = DEFAULT_INPUT,
    model_path: Path = DEFAULT_MODEL,
    assignments_path: Path = DEFAULT_ASSIGNMENTS,
    diagnostics_path: Path = DEFAULT_DIAGNOSTICS,
    profiles_path: Path = DEFAULT_PROFILES,
    figures_dir: Path = DEFAULT_FIGURES,
    k_values: Sequence[int] = tuple(range(2, 11)),
    silhouette_sample_size: int = 5000,
    n_init: int = 20,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Select K by sampled silhouette, save its model, assignments, and profiles."""
    input_path, model_path, assignments_path, diagnostics_path, profiles_path, figures_dir = map(
        Path,
        (
            input_path,
            model_path,
            assignments_path,
            diagnostics_path,
            profiles_path,
            figures_dir,
        ),
    )
    diagnostics_plot = figures_dir / "kmeans_diagnostics.png"
    profiles_plot = figures_dir / "kmeans_cluster_profiles.png"
    outputs = (
        model_path,
        assignments_path,
        diagnostics_path,
        profiles_path,
        diagnostics_plot,
        profiles_plot,
    )
    existing = [path for path in outputs if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "Refusing to overwrite clustering outputs; pass --overwrite: "
            + ", ".join(str(path) for path in existing)
        )
    frame = load_product_clustering_data(input_path)
    repeated_mask = frame["total_complaint_count"].ge(2)
    clustering_frame = frame.loc[repeated_mask].copy()
    if clustering_frame["product_key_candidate"].nunique() < max(k_values) + 1:
        raise ValueError(
            "Too few repeated-report candidate groups for the requested K range."
        )
    matrix, scaler = transform_numeric_features(clustering_frame)
    diagnostics, models = _evaluate_k_values(
        matrix,
        k_values,
        silhouette_sample_size=silhouette_sample_size,
        n_init=n_init,
    )
    selected_row = diagnostics.sort_values(
        ["silhouette_sampled", "davies_bouldin"],
        ascending=[False, True],
    ).iloc[0]
    selected_k = int(selected_row["k"])
    selected_model = models[selected_k]
    labels = selected_model.labels_
    profiles = _cluster_profiles(clustering_frame, labels)
    assignments = frame[list(IDENTIFIER_COLUMNS)].copy()
    assignments["cluster"] = pd.Series(pd.NA, index=assignments.index, dtype="Int64")
    assignments.loc[repeated_mask, "cluster"] = labels
    assignments["clustering_status"] = np.where(
        repeated_mask,
        "clustered_repeated_candidate_group",
        "excluded_single_report_candidate_group",
    )

    model_path.parent.mkdir(parents=True, exist_ok=True)
    assignments_path.parent.mkdir(parents=True, exist_ok=True)
    diagnostics_path.parent.mkdir(parents=True, exist_ok=True)
    profiles_path.parent.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    dump(
        {
            "scaler": scaler,
            "kmeans": selected_model,
            "numeric_features": list(NUMERIC_FEATURES),
            "log1p_features": list(COUNT_FEATURES),
            "selected_k": selected_k,
            "selection_metric": "sampled silhouette, with Davies-Bouldin tie-break",
            "random_state": 42,
            "minimum_report_count_for_fit": 2,
        },
        model_path,
    )
    assignments.to_csv(assignments_path, index=False)
    diagnostics.to_csv(diagnostics_path, index=False)
    profiles.to_csv(profiles_path, index=False)
    _plot_diagnostics(diagnostics, diagnostics_plot)
    _plot_profiles(profiles, profiles_plot)

    return {
        "candidate_groups": len(frame),
        "clustered_groups": len(clustering_frame),
        "single_report_groups_excluded_from_fit": int((~repeated_mask).sum()),
        "k_values": diagnostics.to_dict(orient="records"),
        "selected_k": selected_k,
        "selected_diagnostics": selected_row.to_dict(),
        "profiles": profiles.to_dict(orient="records"),
        "model_path": str(model_path),
        "assignments_path": str(assignments_path),
        "diagnostics_path": str(diagnostics_path),
        "profiles_path": str(profiles_path),
        "diagnostics_plot": str(diagnostics_plot),
        "profiles_plot": str(profiles_plot),
        "model_results": diagnostics,
    }
