import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.pipeline import Pipeline

from src.gradient_boosting import (
    _feature_importance,
    _pipeline,
    _validation_grid,
)
from src.regression import NUMERIC_FEATURES, _design_matrix


def test_gradient_boosting_grid_is_explicit_and_validation_mae_ready():
    grid = _validation_grid()

    assert len(grid) == 16
    assert len(
        {
            (
                item["n_estimators"],
                item["learning_rate"],
                item["max_depth"],
                item["min_samples_leaf"],
            )
            for item in grid
        }
    ) == 16
    assert all(item["n_estimators"] in (100, 200) for item in grid)
    assert all(item["learning_rate"] in (0.03, 0.1) for item in grid)


def test_gradient_boosting_pipeline_exports_encoded_input_importances():
    rows = []
    for month_index in range(12):
        for category_index, category in enumerate(("Kitchen", "Baby")):
            row = {
                "product_category": category,
                "feature_month": pd.Period("2020-01", freq="M") + month_index,
            }
            row.update(
                {
                    feature: float(month_index + category_index + 1)
                    for feature in NUMERIC_FEATURES
                }
            )
            rows.append(row)
    frame = pd.DataFrame(rows)
    design = _design_matrix(frame)
    target = pd.Series(
        [float(index % 7 + index // 2) for index in range(len(frame))]
    )
    model = _pipeline(
        n_estimators=10,
        learning_rate=0.1,
        max_depth=2,
        min_samples_leaf=2,
    )
    model.fit(design, target)

    importance = _feature_importance(model)
    prediction = model.predict(design)
    assert isinstance(model, Pipeline)
    assert isinstance(model.named_steps["regressor"], GradientBoostingRegressor)
    assert prediction.shape == target.shape
    assert np.isclose(importance["importance"].sum(), 1.0)
    assert importance["feature_group"].eq("product_category").any()
    assert set(NUMERIC_FEATURES).issubset(set(importance["feature_group"]))
