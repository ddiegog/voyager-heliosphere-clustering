"""Build the feature matrices of the clustering experiments.

The variants and the reasons for each feature are described in
``docs/experiments.md``; the evidence is in ``notebooks/03_eda.ipynb``.

Usage (from the project root)::

    python -m src.features              # print the size of every variant

    from src.features import build_matrix
    X, X_scaled, pipeline, regions = build_matrix("A_full")

``regions`` is for validation and plot colours only. It is never a feature.
"""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    QuantileTransformer,
    RobustScaler,
    StandardScaler,
)

from src.clean import OUTPUT_PATH

# Angles (theta = flow elevation, phi = flow azimuth, in degrees) are used as
# they are, NOT as sin/cos. They are signed angles around 0, and their real
# range (hourly: theta -66 to 48, phi -85 to 81) is far from the +-180 wrap,
# so nearby directions always have nearby numbers. Passing through 0 is not a
# wrap. See the angle check in notebooks/04_features.ipynb.

_A_FULL = [
    "v_flow", "theta", "phi", "log10_t_p", "log10_n_p", "log10_b_avg",
    "b_fluct_rel", "log10_lecp_2", "log10_crs_1", "log10_crs_17",
]
_B_FULL = [
    "log10_b_avg", "b_fluct_rel", "bt", "bn",
    "log10_lecp_2", "log10_crs_1", "log10_crs_17",
]


def _without(features: list[str], *names: str) -> list[str]:
    return [f for f in features if f not in names]

# Field direction, independent of field strength: component / |B| (daily means).
_DERIVED = {"bt_dir": "bt", "bn_dir": "bn"}
_B_DIR = [{"bt": "bt_dir", "bn": "bn_dir"}.get(f, f) for f in _without(_B_FULL, "b_fluct_rel")]


# Date ranges are inclusive. A ends with the plasma data, B with the particles.
_PERIOD_A = {"start": "1977-01-01", "end": "2018-11-04"}
_PERIOD_B = {"start": "1977-01-01", "end": "2022-03-31"}

VARIANTS: dict[str, dict] = {
    "A_core": {**_PERIOD_A, "features": _without(_A_FULL, "log10_n_p", "b_fluct_rel")},
    "A_full": {**_PERIOD_A, "features": _A_FULL},
    "A_no_density": {**_PERIOD_A, "features": _without(_A_FULL, "log10_n_p")},
    "A_no_crs17": {**_PERIOD_A, "features": _without(_A_FULL, "log10_crs_17")},
    "A_no_fluct": {**_PERIOD_A, "features": _without(_A_FULL, "b_fluct_rel")},
    "A_minimal": {**_PERIOD_A, "features": ["v_flow", "log10_t_p"]},
    "B_core": {**_PERIOD_B, "features": _without(_B_FULL, "b_fluct_rel")},  # = B_no_fluct
    "B_core_dir": {**_PERIOD_B, "features": _B_DIR},
    "B_full": {**_PERIOD_B, "features": _B_FULL},
    "B_no_crs17": {**_PERIOD_B, "features": _without(_B_FULL, "log10_crs_17")},
    "B_no_fluct": {**_PERIOD_B, "features": _without(_B_FULL, "b_fluct_rel")},
}

CLIP = 3.0


def _robust_clip() -> Pipeline:
    """RobustScaler, then limit every scaled value to [-CLIP, CLIP]."""
    clip = FunctionTransformer(np.clip, kw_args={"a_min": -CLIP, "a_max": CLIP})
    return Pipeline([("robust", RobustScaler()), ("clip", clip)])


def _quantile() -> QuantileTransformer:
    """Map each feature's ranks to a normal distribution."""
    return QuantileTransformer(output_distribution="normal", random_state=42)


SCALERS = {"robust": RobustScaler, "standard": StandardScaler,
           "robust_clip": _robust_clip, "quantile": _quantile}


class FeatureMatrix(NamedTuple):
    X: pd.DataFrame          # unscaled features, one row per day
    X_scaled: np.ndarray     # same rows and columns, scaled
    pipeline: Pipeline       # fitted; use it to transform or inverse-transform
    regions: pd.Series       # for validation only, aligned with X


def build_matrix(
    variant: str,
    scaler: str = "standard",
    exclude_planets: bool = True,
    path: Path = OUTPUT_PATH,
    min_dist_au: float | None = None,
) -> FeatureMatrix:
    """Return the feature matrix of one experiment variant.

    Only days with every feature present are kept (complete cases). The scaler
    is fitted on all of those days, which suits unsupervised exploration. A
    supervised model must instead fit it on the training period only.

    ``min_dist_au`` keeps only days at least that far from the Sun. Distance is
    used to select the days, never as a feature.
    """
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant {variant!r}. Choose from {list(VARIANTS)}.")
    if scaler not in SCALERS:
        raise ValueError(f"Unknown scaler {scaler!r}. Choose from {list(SCALERS)}.")
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `python -m src.clean` first.")

    config = VARIANTS[variant]
    daily = pd.read_parquet(path).loc[config["start"]:config["end"]]
    if exclude_planets:
        daily = daily[~daily["planet_encounter"]]
    if min_dist_au is not None:
        daily = daily[daily["dist_au"] >= min_dist_au]
    field = daily["b_avg"].where(daily["b_avg"] > 0)
    daily = daily.assign(**{new: daily[col] / field for new, col in _DERIVED.items()})
    daily = daily.dropna(subset=config["features"])

    X = daily[config["features"]].copy()
    pipeline = Pipeline([("scale", SCALERS[scaler]())])
    X_scaled = pipeline.fit_transform(X)
    return FeatureMatrix(X, X_scaled, pipeline, daily["region"].copy())


def main() -> None:
    """Print how many days each variant keeps, in total and per region."""
    rows = {}
    for name in VARIANTS:
        matrix = build_matrix(name)
        rows[name] = {"features": matrix.X.shape[1], "days": len(matrix.X),
                      **matrix.regions.value_counts().to_dict()}
    table = pd.DataFrame(rows).T.fillna(0).astype(int)
    print("Scaler: standard | planet encounter days excluded\n")
    print(table.to_string())


if __name__ == "__main__":
    main()
