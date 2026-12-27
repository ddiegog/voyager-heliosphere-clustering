"""The final three-region map (Phase 5c): fit, name and fuse the two experiments.

Nothing here reads the region labels. Clusters are named by physical rules on
their median values, and the two experiments are combined day by day.
"""

from __future__ import annotations

from typing import NamedTuple

import pandas as pd

from src.clustering import fit_kmeans
from src.features import FeatureMatrix, build_matrix

NO_DATA = "no data"
MIN_DIST_B_AU = 15
# The final configurations chosen in Phase 5b.
FINAL = {
    "A": {"variant": "A_core", "scaler": "standard", "k": 2, "min_dist_au": None},
    "B": {"variant": "B_core_dir", "scaler": "robust", "k": 3, "min_dist_au": MIN_DIST_B_AU},
}
RULES = {
    1: "B says interstellar",
    2: "A's label (plasma available)",
    3: "B's label (no A label)",
    4: NO_DATA,
}


class Experiment(NamedTuple):
    matrix: FeatureMatrix
    cluster: pd.Series      # cluster number per day
    names: dict[int, str]   # cluster number -> region name
    medians: pd.DataFrame   # one row per cluster, with the name given to it

    @property
    def region(self) -> pd.Series:
        """The named region of every clustered day."""
        return self.cluster.map(self.names)


def name_a(medians: pd.DataFrame) -> dict[int, str]:
    """Experiment A: the cluster with the lower median speed is the heliosheath."""
    sheath = medians["v_flow"].idxmin()
    return {c: "heliosheath" if c == sheath else "solar_wind" for c in medians.index}


def name_b(medians: pd.DataFrame) -> dict[int, str]:
    """Experiment B: strongest field is interstellar; of the rest, more protons is sheath."""
    interstellar = medians["log10_b_avg"].idxmax()
    sheath = medians.drop(index=interstellar)["log10_crs_1"].idxmax()
    return {c: "interstellar" if c == interstellar else
            "heliosheath" if c == sheath else "solar_wind" for c in medians.index}


def fit_experiment(which: str, random_state: int = 42) -> Experiment:
    """Fit the final K-Means of experiment ``"A"`` or ``"B"`` and name its clusters."""
    config = FINAL[which]
    matrix = build_matrix(config["variant"], scaler=config["scaler"],
                          min_dist_au=config["min_dist_au"])
    labels, _ = fit_kmeans(matrix.X_scaled, config["k"], random_state=random_state)
    cluster = pd.Series(labels, index=matrix.X.index, name="cluster")
    medians = matrix.X.groupby(cluster).median()
    names = (name_a if which == "A" else name_b)(medians)
    medians.insert(0, "days", cluster.value_counts().sort_index())
    medians.insert(0, "name", pd.Series(names))
    return Experiment(matrix, cluster, names, medians)


def fuse(a: pd.Series, b: pd.Series, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Combine the region labels of A and B, one row per day of ``index``.

    Return columns ``a``, ``b`` (missing where an experiment has no label),
    ``region`` and ``rule`` (the key in :data:`RULES` that decided the day).
    """
    days = pd.DataFrame({"a": a.reindex(index), "b": b.reindex(index)}, index=index)
    days["region"], days["rule"] = NO_DATA, 4
    # Applied from the weakest rule to the strongest, so later lines win.
    for rule, mask, source in [(3, days.b.notna(), days.b),
                               (2, days.a.notna(), days.a),
                               (1, days.b == "interstellar", days.b)]:
        days.loc[mask, "region"] = source[mask]
        days.loc[mask, "rule"] = rule
    return days
