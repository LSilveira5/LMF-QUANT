"""Static, deterministic SVG line charts for the reports (B4.4 U2). No script, no external resource, no namespace URL (inline SVG
inside HTML5 needs none). Same input -> same bytes: fixed stride downsampling that always keeps the last point, coordinates with
one decimal, ticks computed from the data only. Every text node and attribute goes through ``htmlkit.esc``.

Colour is series IDENTITY (strategy / benchmark / ...), never a verdict: classes ``s0``, ``s1``, ``s2`` of the report style."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd

from lmf_quant.reporting.htmlkit import NR, Safe, esc

W, H = 760, 280
ML, MR, MT, MB = 58, 14, 12, 30
MAX_POINTS = 300
Y_TICKS = 5
X_LABELS = 5


def stride_index(n: int, max_points: int = MAX_POINTS) -> np.ndarray:
    """Indices of at most ``max_points`` evenly spread points of ``n``, first and last always included."""
    if n <= max_points:
        return np.arange(n)
    return np.unique(np.linspace(0, n - 1, max_points).round().astype(int))


def _nice_ticks(lo: float, hi: float, k: int = Y_TICKS) -> list[float]:
    if not hi > lo:
        return [lo]
    return [lo + (hi - lo) * i / (k - 1) for i in range(k)]


def line_chart(uid: str, title: str, desc: str, index: pd.DatetimeIndex, series: Sequence[tuple[str, np.ndarray]],
               y_fmt: Callable[[float], str]) -> Safe:
    """One SVG: ``series`` = [(label, values aligned to ``index``)], at most three; NaN / None breaks the line. ``uid`` makes the
    title / desc ids unique inside the document. With no finite point the figure says so instead of drawing."""
    n = len(index)
    arrays = [np.asarray(v, dtype=float) for _, v in series]
    finite_all = np.concatenate([a[np.isfinite(a)] for a in arrays]) if arrays else np.array([])
    head = (f'<svg class="chart" viewBox="0 0 {W} {H}" role="img" aria-labelledby="t-{esc(uid)} d-{esc(uid)}">'
            f'<title id="t-{esc(uid)}">{esc(title)}</title><desc id="d-{esc(uid)}">{esc(desc)}</desc>')
    if n < 2 or finite_all.size == 0:
        return Safe(head + f'<text x="{ML}" y="{H // 2}">{esc(NR)}: série sem pontos finitos</text></svg>')
    lo, hi = float(finite_all.min()), float(finite_all.max())
    pad = (hi - lo) * 0.05 or abs(hi) * 0.05 or 1.0
    lo, hi = lo - pad, hi + pad
    x0, x1, y0, y1 = ML, W - MR, MT, H - MB
    idx = stride_index(n)

    def X(i: int) -> float:
        return x0 + (x1 - x0) * (i / (n - 1))

    def Y(v: float) -> float:
        return y1 - (y1 - y0) * ((v - lo) / (hi - lo))

    parts = [head]
    for t in _nice_ticks(lo, hi):
        y = Y(t)
        parts.append(f'<line class="grid" x1="{x0}" y1="{y:.1f}" x2="{x1}" y2="{y:.1f}"/>'
                     f'<text x="{x0 - 5}" y="{y + 3.5:.1f}" text-anchor="end">{esc(y_fmt(t))}</text>')
    parts.append(f'<line class="axis" x1="{x0}" y1="{y1}" x2="{x1}" y2="{y1}"/>')
    labels = sorted({int(round(i * (n - 1) / (X_LABELS - 1))) for i in range(X_LABELS)})
    fmt = "%Y-%m-%d" if (index[-1] - index[0]).days <= 400 else "%Y-%m"      # a short series needs the day to tell its labels apart
    for i in labels:
        anchor = "start" if i == labels[0] else "end" if i == labels[-1] else "middle"
        parts.append(f'<text x="{X(i):.1f}" y="{H - 10}" text-anchor="{anchor}">{esc(index[i].strftime(fmt))}</text>')
    for k, a in enumerate(arrays):
        d, pen = [], False
        for i in idx:
            v = a[i]
            if not math.isfinite(v):
                pen = False
                continue
            d.append(f"{'L' if pen else 'M'}{X(int(i)):.1f},{Y(float(v)):.1f}")
            pen = True
        parts.append(f'<path class="s{min(k, 2)}" d="{"".join(d)}"/>')
    parts.append("</svg>")
    return Safe("".join(parts))


def legend(labels: Sequence[str]) -> Safe:
    return Safe("".join(f'<span class="sw s{min(k, 2)}"></span>{esc(lab)}' for k, lab in enumerate(labels)))
