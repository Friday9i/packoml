"""Minimal packing plot helper (matplotlib optional)."""

from __future__ import annotations

import numpy as np


def plot_packing_xy(x: np.ndarray, r: float, ax=None):
    try:
        import matplotlib.pyplot as plt
    except ImportError as e:
        raise ImportError("matplotlib required for plot_packing_xy") from e
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 5))
    th = np.linspace(0, 2 * np.pi, 200)
    ax.plot(np.cos(th), np.sin(th), "k-", lw=0.8)
    for i in range(x.shape[0]):
        c = plt.Circle((x[i, 0], x[i, 1]), r, fill=False, ec="C0", lw=0.6)
        ax.add_patch(c)
    ax.set_aspect("equal")
    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(-1.05, 1.05)
    return ax