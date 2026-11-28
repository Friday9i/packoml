"""Packing visualization helpers (matplotlib optional)."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def plot_packing_xy(x: np.ndarray, r: float, ax=None, title: str | None = None):
    """Draw container unit circle + equal circles of radius r."""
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
    if title:
        ax.set_title(title)
    return ax


def save_packing_png(
    x: np.ndarray,
    r: float,
    path: Path | str,
    title: str | None = None,
) -> Path:
    """Save a simple PNG of the packing (no-op-friendly if matplotlib missing)."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as e:
        raise ImportError("matplotlib required for save_packing_png") from e
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 5))
    plot_packing_xy(x, r, ax=ax, title=title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path
