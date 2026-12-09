"""
viz.py — shared plotting style and figure export.

Keeps every chart in reports/figures consistent: same fonts, same grid,
same export size, and the takeaway printed under the title is part of the
figure itself (README rule: every chart carries a one-line takeaway).
"""
from __future__ import annotations

import pathlib

import matplotlib as mpl
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[1]
FIGURES = ROOT / "reports" / "figures"

INK = "#1b1b1f"
MUTED = "#6b6b76"
GRID = "#e6e6ea"
ACCENT = "#c2410c"      # late / bad
ACCENT_SOFT = "#f4a582"
GOOD = "#0f766e"        # on time / good
NEUTRAL = "#334155"


def apply_style() -> None:
    mpl.rcParams.update(
        {
            "figure.dpi": 130,
            "savefig.dpi": 150,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": GRID,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "text.color": INK,
            "font.family": "DejaVu Sans",
            "legend.frameon": False,
            "legend.fontsize": 9.5,
        }
    )


def titled(ax, title: str, takeaway: str | None = None, ylabel: str | None = None,
           xlabel: str | None = None) -> None:
    """Title plus a small, muted takeaway line so the chart explains itself."""
    if takeaway:
        ax.set_title(f"{title}\n", loc="left")
        ax.text(0, 1.015, takeaway, transform=ax.transAxes, fontsize=9.5,
                color=MUTED, va="bottom")
    else:
        ax.set_title(title, loc="left")
    if ylabel:
        ax.set_ylabel(ylabel)
    if xlabel:
        ax.set_xlabel(xlabel)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def save(fig, name: str) -> pathlib.Path:
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / f"{name}.png"
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"saved {path.relative_to(ROOT)}")
    return path


def bar_labels(ax, fmt: str = "{:.1f}%", pad: float = 3, fontsize: int = 9) -> None:
    for p in ax.patches:
        h = p.get_height()
        ax.annotate(
            fmt.format(h),
            (p.get_x() + p.get_width() / 2, h),
            xytext=(0, pad),
            textcoords="offset points",
            ha="center",
            fontsize=fontsize,
            color=MUTED,
        )
