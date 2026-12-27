"""Cluster and region colours shared by the clustering plots."""

from __future__ import annotations

import matplotlib.pyplot as plt

from src.clustering import NOISE

# Fixed order, largest cluster first. Clusters beyond the 8th share one dark grey.
CLUSTER_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600",
                  "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
OTHER_COLOR, NOISE_COLOR = "#4d4d4d", "#c4c4c4"
# The three regions of the heliosphere, and days without a label.
REGION_COLORS = {"solar_wind": "#257de0", "heliosheath": "#f47230",
                 "interstellar": "#00b894", "no data": "#c4c4c4"}
REGION_NAMES = {"solar_wind": "Solar wind", "heliosheath": "Heliosheath",
                "interstellar": "Interstellar space", "no data": "No label"}


def colors_of(labels) -> list[str]:
    """One colour per point, from its cluster label."""
    return [NOISE_COLOR if label == NOISE else
            CLUSTER_COLORS[label] if label < len(CLUSTER_COLORS) else OTHER_COLOR
            for label in labels]


def legend_of(labels) -> list:
    """Legend handles matching :func:`colors_of`."""
    ids = sorted(set(labels) - {NOISE})
    items = [(f"cluster {i}", CLUSTER_COLORS[i]) for i in ids[:len(CLUSTER_COLORS)]]
    if len(ids) > len(CLUSTER_COLORS):
        items.append(("other clusters", OTHER_COLOR))
    if NOISE in set(labels):
        items.append(("noise", NOISE_COLOR))
    return [plt.Line2D([], [], marker="o", ls="", color=c, label=n) for n, c in items]
