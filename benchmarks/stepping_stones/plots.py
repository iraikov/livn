"""
Figures and a summary table of RPL records.

The figures compare, for each benchmark level, how well a linear readout of
the ground-truth responses and of each surrogate's responses predicts every
target, the retention ratio between the two, the offloading integral, and
the multiplier over episodes. Level CS is shown as a capacity spectrum by
polynomial degree. Everything is computed from the records alone, so the
figures can be redrawn from a run's ``records.jsonl`` at any time.

In every retention-like bar, the solid part is the capped value (credit up to
the ground truth) and a hatched part above it is the raw value's excess.

Usage::

    PYTHONPATH=benchmarks python -m stepping_stones.plots --run-dir RUN
"""

import argparse
import csv
import logging
import math
import os
import re
from collections import OrderedDict
from collections.abc import Iterable, Sequence

import matplotlib.style
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from .records import RecordLog
from .rpl import RPLRecord
from .targets import LEVELS

logger = logging.getLogger("stepping_stones.plots")

STYLE = "ggplot"
RC = {
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "hatch.linewidth": 0.8,
}

GROUND_TRUTH = "Ground truth"
GROUND_TRUTH_COLOR = "#3C3C3C"
MUTED_TEXT = "#8A8A8A"

# Categorical hues in a fixed order, checked for color-vision deficiency
# separation and lightness on the gray ggplot panel.
PALETTE = (
    "#348ABD",
    "#E24A33",
    "#8EBA42",
    "#988ED5",
    "#B8860B",
    "#17A2A2",
    "#A0522D",
    "#D45AA8",
)

# Surrogates with a fixed slot, so a surrogate keeps its color across runs
# whatever other surrogates a run includes.
KNOWN_SURROGATES = (
    "RidgeStatic",
    "MLPStatic",
    "EmpiricalNull",
    "CoupledGLM",
    "S5",
    "ProbabilisticEnsemble",
    "ControlledLatentODE",
    "CausalSTNDT",
)

TABLE_COLUMNS = (
    "dataset",
    "variant",
    "surrogate",
    "level",
    "family",
    "target",
    "output",
    "feasible",
    "r2_gt",
    "r2_sur",
    "retention",
    "retention_capped",
    "r2_final",
    "integral_norm_capped",
    "integral_norm",
    "control_zero_integral_norm_capped",
    "control_shuffled_integral_norm_capped",
)


def surrogate_colors(names: Iterable[str]) -> dict[str, str]:
    """
    Color of each surrogate.

    Known surrogates take their fixed slot of :data:`PALETTE`; other names
    take the remaining slots in sorted order, and gray once the slots run out.

    Args:
        names: Surrogate names of one figure or run.
    """
    names = sorted(set(names))
    colors = {}
    for name in names:
        if name in KNOWN_SURROGATES:
            colors[name] = PALETTE[KNOWN_SURROGATES.index(name)]
    free = [
        c
        for i, c in enumerate(PALETTE)
        if KNOWN_SURROGATES[i] not in names and c not in colors.values()
    ]
    for name in names:
        if name not in colors:
            colors[name] = free.pop(0) if free else MUTED_TEXT
    return colors


def surrogate_order(names: Iterable[str]) -> list[str]:
    """
    Surrogates in palette order: known ones first, then the rest sorted.
    """
    names = set(names)
    known = [n for n in KNOWN_SURROGATES if n in names]
    return known + sorted(names - set(known))


def cs_degree(target: str) -> int:
    """
    Total polynomial degree of a Level CS target named ``cs_i_j...``.
    """
    return sum(int(t) for t in target.split("_")[1:])


def _positive(values: Sequence[float]) -> np.ndarray:
    return np.maximum(np.asarray(values, dtype=float), 0.0)


def capacity_by_degree(
    records: Sequence[RPLRecord],
) -> tuple[list[int], np.ndarray, dict[str, dict[str, np.ndarray]]]:
    """
    Capacity spectrum of the ground truth and of each surrogate.

    The capacity of a set of targets is the sum of their readout R^2 values,
    each clipped below at 0. For a surrogate, the raw capacity sums its own
    clipped R^2; the capped capacity sums, per target, the smaller of its
    clipped R^2 and the ground truth's, so only capacity the ground truth
    also has is counted.

    Args:
        records: Level CS records of one dataset and response variant.

    Returns:
        The degrees present, the ground-truth capacity per degree, and per
        surrogate a dictionary with ``raw`` and ``capped`` capacity per degree.
    """
    degrees = sorted({cs_degree(r.target) for r in records})
    index = {d: i for i, d in enumerate(degrees)}
    gt = np.zeros(len(degrees))
    seen = set()
    out: dict[str, dict[str, np.ndarray]] = {}
    for r in records:
        i = index[cs_degree(r.target)]
        g = float(_positive(r.r2_gt).sum())
        if r.target not in seen:
            gt[i] += g
            seen.add(r.target)
        s = float(_positive(r.r2_sur).sum())
        entry = out.setdefault(
            r.surrogate,
            {"raw": np.zeros(len(degrees)), "capped": np.zeros(len(degrees))},
        )
        entry["raw"][i] += s
        entry["capped"][i] += min(s, g)
    return degrees, gt, out


def _ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0.0, num / np.where(den > 0.0, den, 1.0), np.nan)


def _label(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9.+-]+", "_", name).strip("_") or "run"


def _new_figure(width: float, height: float, rows: int = 1, cols: int = 1):
    fig = Figure(figsize=(width, height))
    axes = fig.subplots(rows, cols, squeeze=False)
    return fig, axes


def _save(fig: Figure, path: str) -> str:
    fig.savefig(path, bbox_inches="tight", dpi=120)
    logger.info("saved %s", path)
    return path


def _offsets(n_series: int) -> tuple[np.ndarray, float]:
    width = 0.8 / max(n_series, 1)
    return (np.arange(n_series) - (n_series - 1) / 2) * width, width


def _clipped_bars(ax, xs, values, width, lo, hi, **kwargs) -> None:
    """
    Bars of ``values`` clipped to ``[lo, hi]``. A clipped bar carries its
    true value as a small label just inside the clipped end, so no value is
    hidden and the label stays clear of the axes title.
    """
    values = np.asarray(values, dtype=float)
    shown = np.clip(values, lo, hi)
    finite = np.isfinite(values)
    ax.bar(np.asarray(xs)[finite], shown[finite], width=width, **kwargs)
    for x, v, s in zip(xs, values, shown, strict=True):
        if np.isfinite(v) and v != s:
            ax.annotate(
                f"{v:.2f}",
                (x, s),
                xytext=(0, 3 if s == lo else -3),
                textcoords="offset points",
                ha="center",
                va="bottom" if s == lo else "top",
                fontsize=7,
                rotation=90,
                color=GROUND_TRUTH_COLOR,
                bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none"},
            )


def _capped_bars(ax, xs, capped, raw, width, color, lo, hi) -> None:
    """
    Solid bars of the capped values with a hatched excess up to the raw
    values where those are higher.
    """
    capped = np.asarray(capped, dtype=float)
    raw = np.asarray(raw, dtype=float)
    _clipped_bars(
        ax, xs, capped, width, lo, hi, color=color, edgecolor="white", linewidth=0.6
    )
    excess = np.isfinite(raw) & np.isfinite(capped) & (raw > capped + 1e-12)
    if excess.any():
        top = np.minimum(raw[excess], hi)
        ax.bar(
            np.asarray(xs)[excess],
            top - capped[excess],
            bottom=capped[excess],
            width=width,
            facecolor="none",
            edgecolor=color,
            hatch="////",
            linewidth=0.0,
        )
        for x, r in zip(np.asarray(xs)[excess], raw[excess], strict=True):
            if r > hi:
                ax.annotate(
                    f"{r:.2f}",
                    (x, hi),
                    xytext=(0, -3),
                    textcoords="offset points",
                    ha="center",
                    va="top",
                    fontsize=7,
                    rotation=90,
                    color=GROUND_TRUTH_COLOR,
                    bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none"},
                )


def _excess_patch() -> Patch:
    return Patch(
        facecolor="none",
        edgecolor=GROUND_TRUTH_COLOR,
        hatch="////",
        linewidth=0.0,
        label="raw value above the capped one",
    )


def _set_categories(
    ax, labels: Sequence[str], muted: Sequence[bool], rotation: float = 30
) -> None:
    """
    Category ticks at 0, 1, ...; muted labels are drawn in gray. The x range
    is fixed so a category without bars keeps its slot.
    """
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=rotation, ha="right" if rotation else "center")
    ax.set_xlim(-0.5, len(labels) - 0.5)
    for tick, m in zip(ax.get_xticklabels(), muted, strict=True):
        if m:
            tick.set_color(MUTED_TEXT)


def _outputs(records: Sequence[RPLRecord]) -> "OrderedDict[tuple[str, str], dict]":
    """
    Target outputs of one level in record order, each with its ground-truth
    R^2, feasibility and, per surrogate, the R^2 and retention values.
    """
    table: OrderedDict[tuple[str, str], dict] = OrderedDict()
    for r in records:
        for k, out in enumerate(r.outputs):
            row = table.setdefault(
                (r.target, out),
                {"r2_gt": r.r2_gt[k], "feasible": r.feasible_outputs[k], "sur": {}},
            )
            row["sur"][r.surrogate] = {
                "r2": r.r2_sur[k],
                "retention": r.retention[k],
                "retention_capped": (
                    r.retention_capped[k] if r.retention_capped else math.nan
                ),
            }
    return table


def plot_readout(
    records: Sequence[RPLRecord],
    title: str,
    path: str,
    feasibility_cutoff: float = 0.1,
) -> str:
    """
    Readout R^2 of the ground truth and each surrogate per target output
    (top), and the retention ratio per target output (bottom).

    Retention is drawn only for feasible outputs; the capped retention is
    solid and the raw excess above 1 is hatched.

    Args:
        records: Records of one level, dataset and response variant.
        title: Figure title.
        path: Output PNG file.
        feasibility_cutoff: Ground-truth R^2 below which a target is
            infeasible, drawn as a reference line.
    """
    table = _outputs(records)
    labels = [out for _, out in table]
    muted = [not row["feasible"] for row in table.values()]
    names = surrogate_order(r.surrogate for r in records)
    colors = surrogate_colors(names)
    x = np.arange(len(labels))

    with matplotlib.style.context(STYLE), matplotlib.rc_context(RC):
        fig, axes = _new_figure(max(8.0, 0.8 * len(labels) + 2.0), 8.0, rows=2)
        ax = axes[0][0]
        series = [(GROUND_TRUTH, [row["r2_gt"] for row in table.values()])] + [
            (
                n,
                [row["sur"].get(n, {}).get("r2", math.nan) for row in table.values()],
            )
            for n in names
        ]
        finite = [v for _, vals in series for v in vals if np.isfinite(v)]
        lo = max(-1.0, min([-0.05, *[v - 0.05 for v in finite]]))
        offsets, width = _offsets(len(series))
        for (name, vals), off in zip(series, offsets, strict=True):
            _clipped_bars(
                ax,
                x + off,
                vals,
                width,
                lo,
                1.05,
                color=colors.get(name, GROUND_TRUTH_COLOR),
                edgecolor="white",
                linewidth=0.6,
                label=name,
            )
        ax.axhline(
            feasibility_cutoff,
            color=GROUND_TRUTH_COLOR,
            linestyle="--",
            linewidth=1.0,
        )
        ax.set_ylim(lo, 1.05)
        ax.set_ylabel("Test $R^2$ of the linear readout")
        ax.set_title("Readout performance: ground truth and surrogates")
        _set_categories(ax, labels, muted)
        handles = [Patch(color=GROUND_TRUTH_COLOR, label=GROUND_TRUTH)]
        handles += [Patch(color=colors[n], label=n) for n in names]
        handles.append(
            Line2D(
                [],
                [],
                color=GROUND_TRUTH_COLOR,
                linestyle="--",
                label=f"feasibility cut-off ({feasibility_cutoff:g})",
            )
        )
        ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(1.01, 0.0))

        ax = axes[1][0]
        raw_all = [
            row["sur"].get(n, {}).get("retention", math.nan)
            for row in table.values()
            if row["feasible"]
            for n in names
        ]
        finite = [v for v in raw_all if np.isfinite(v)]
        hi = max(1.25, min(3.0, max(finite, default=1.0) * 1.08))
        lo = max(-0.5, min([0.0, *[v - 0.05 for v in finite]]))
        offsets, width = _offsets(len(names))
        for name, off in zip(names, offsets, strict=True):
            capped, raw = [], []
            for row in table.values():
                cell = row["sur"].get(name, {})
                ok = row["feasible"]
                capped.append(
                    cell.get("retention_capped", math.nan) if ok else math.nan
                )
                raw.append(cell.get("retention", math.nan) if ok else math.nan)
            _capped_bars(ax, x + off, capped, raw, width, colors[name], lo, hi)
        for i, m in enumerate(muted):
            if m:
                ax.text(
                    i,
                    0.5 * (lo + hi),
                    "infeasible",
                    rotation=90,
                    ha="center",
                    va="center",
                    fontsize=8,
                    color=MUTED_TEXT,
                )
        ax.axhline(1.0, color=GROUND_TRUTH_COLOR, linestyle="--", linewidth=1.0)
        ax.set_ylim(lo, hi)
        ax.set_ylabel("Retention $R^2_{sur} / R^2_{gt}$")
        ax.set_title("Retention ratio (feasible targets)")
        _set_categories(ax, labels, muted)
        handles = [Patch(color=colors[n], label=n) for n in names]
        handles += [
            Line2D(
                [],
                [],
                color=GROUND_TRUTH_COLOR,
                linestyle="--",
                label="ground-truth level (1)",
            ),
            _excess_patch(),
        ]
        ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(1.01, 0.0))
        fig.suptitle(title, fontsize=12)
        fig.tight_layout()
        return _save(fig, path)


def plot_offloading(records: Sequence[RPLRecord], title: str, path: str) -> str:
    """
    Normalized offloading integral per task and surrogate: the capped
    integral as bars, the raw integral as a dark tick on each bar. Infeasible
    tasks are marked and get no bars, since their ceiling is too low for
    either integral to mean much.

    Args:
        records: Records of one level, dataset and response variant.
        title: Figure title.
        path: Output PNG file.
    """
    targets = list(OrderedDict.fromkeys(r.target for r in records))
    feasible = {r.target: r.feasible for r in records}
    names = surrogate_order(r.surrogate for r in records)
    colors = surrogate_colors(names)
    by_key = {(r.surrogate, r.target): r for r in records}
    x = np.arange(len(targets))
    offsets, width = _offsets(len(names))

    with matplotlib.style.context(STYLE), matplotlib.rc_context(RC):
        fig, axes = _new_figure(max(8.0, 0.8 * len(targets) + 2.0), 4.5)
        ax = axes[0][0]
        for name, off in zip(names, offsets, strict=True):
            recs = [by_key.get((name, t)) if feasible[t] else None for t in targets]
            capped = [r.integral_norm_capped if r else math.nan for r in recs]
            raw = np.array([r.integral_norm if r else math.nan for r in recs])
            _clipped_bars(
                ax,
                x + off,
                capped,
                width,
                0.0,
                1.05,
                color=colors[name],
                edgecolor="white",
                linewidth=0.6,
            )
            shown = raw > 0.0
            ax.scatter(
                (x + off)[shown],
                raw[shown],
                marker="_",
                s=(width * 140) ** 2 / 4,
                color=GROUND_TRUTH_COLOR,
                linewidths=1.5,
                zorder=3,
            )
        for i, t in enumerate(targets):
            if not feasible[t]:
                ax.text(
                    i,
                    0.5,
                    "infeasible",
                    rotation=90,
                    ha="center",
                    va="center",
                    fontsize=8,
                    color=MUTED_TEXT,
                )
        ax.set_ylim(0.0, 1.05)
        ax.set_ylabel(r"Normalized offloading integral $\bar{I}$")
        ax.set_title("Surrogate quality (higher = less residual work)")
        _set_categories(ax, targets, [not feasible[t] for t in targets])
        handles = [Patch(color=colors[n], label=f"{n} (capped)") for n in names]
        handles.append(
            Line2D(
                [],
                [],
                color=GROUND_TRUTH_COLOR,
                marker="_",
                linestyle="none",
                markersize=12,
                markeredgewidth=1.5,
                label="raw",
            )
        )
        ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(1.01, 0.0))
        fig.suptitle(title, fontsize=12)
        fig.tight_layout()
        return _save(fig, path)


def plot_lambda(records: Sequence[RPLRecord], title: str, path: str) -> str:
    """
    Multiplier of the capped integral over episodes, one panel per task and
    one line per surrogate.

    Args:
        records: Records of one level, dataset and response variant.
        title: Figure title.
        path: Output PNG file.
    """
    targets = list(OrderedDict.fromkeys(r.target for r in records))
    feasible = {r.target: r.feasible for r in records}
    names = surrogate_order(r.surrogate for r in records)
    colors = surrogate_colors(names)
    by_key = {(r.surrogate, r.target): r for r in records}
    n_cols = min(4, len(targets))
    n_rows = -(-len(targets) // n_cols)

    with matplotlib.style.context(STYLE), matplotlib.rc_context(RC):
        fig, axes = _new_figure(
            max(7.0, 4.0 * n_cols), 3.2 * n_rows + 0.6, rows=n_rows, cols=n_cols
        )
        for i, target in enumerate(targets):
            ax = axes[i // n_cols][i % n_cols]
            top = 0.0
            for name in names:
                r = by_key.get((name, target))
                lam = (r.lambda_history_capped or r.lambda_history) if r else []
                if lam:
                    ax.plot(np.arange(len(lam)), lam, color=colors[name], linewidth=1.5)
                    top = max(top, float(np.max(lam)))
            ax.axhline(0.0, color="black", linestyle=":", linewidth=0.8)
            if top <= 0.0:
                ax.set_ylim(-0.05, 1.0)
            ok = feasible[target]
            title_kw = {} if ok else {"color": MUTED_TEXT}
            ax.set_title(
                target if ok else f"{target} (infeasible)", fontsize=9, **title_kw
            )
            ax.set_xlabel("Episode")
            ax.set_ylabel(r"$\lambda_t$")
        for i in range(len(targets), n_rows * n_cols):
            axes[i // n_cols][i % n_cols].set_visible(False)
        fig.suptitle(title, fontsize=12)
        fig.legend(
            handles=[
                Line2D([], [], color=colors[n], linewidth=1.5, label=n) for n in names
            ],
            loc="lower center",
            ncol=len(names),
        )
        fig.tight_layout(rect=(0.0, 0.6 / (3.2 * n_rows + 0.6), 1.0, 1.0))
        return _save(fig, path)


def plot_capacity(
    records: Sequence[RPLRecord],
    title: str,
    path: str,
    feasibility_cutoff: float = 0.1,
) -> str:
    """
    Capacity spectrum (top) and the fraction of the ground truth's capacity
    each surrogate keeps (bottom), per total polynomial degree.

    The fraction is left out where the ground truth's capacity at a degree
    is below ``feasibility_cutoff``, since a ratio of two small numbers says
    little.

    Args:
        records: Level CS records of one dataset and response variant.
        title: Figure title.
        path: Output PNG file.
        feasibility_cutoff: Smallest ground-truth capacity at which the
            fraction is drawn.
    """
    degrees, gt, sur = capacity_by_degree(records)
    small = gt < feasibility_cutoff
    names = surrogate_order(sur)
    colors = surrogate_colors(names)
    x = np.arange(len(degrees))

    with matplotlib.style.context(STYLE), matplotlib.rc_context(RC):
        fig, axes = _new_figure(max(8.0, 0.9 * len(degrees) + 3.0), 8.0, rows=2)
        ax = axes[0][0]
        offsets, width = _offsets(1 + len(names))
        ax.bar(
            x + offsets[0],
            gt,
            width=width,
            color=GROUND_TRUTH_COLOR,
            edgecolor="white",
            linewidth=0.6,
            label=GROUND_TRUTH,
        )
        hi = (
            max(
                [1.0, float(gt.max(initial=0.0))]
                + [float(v["raw"].max(initial=0.0)) for v in sur.values()]
            )
            * 1.1
        )
        for name, off in zip(names, offsets[1:], strict=True):
            _capped_bars(
                ax,
                x + off,
                sur[name]["capped"],
                sur[name]["raw"],
                width,
                colors[name],
                0.0,
                hi,
            )
        ax.set_ylim(0.0, hi)
        ax.set_ylabel(r"Capacity $\sum \max(R^2, 0)$")
        ax.set_title("Capacity per polynomial degree")
        _set_categories(ax, [str(d) for d in degrees], small, rotation=0)
        ax.set_xlabel("Total degree $i + j$")
        handles = [Patch(color=GROUND_TRUTH_COLOR, label=GROUND_TRUTH)]
        handles += [Patch(color=colors[n], label=n) for n in names]
        handles.append(_excess_patch())
        ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(1.01, 0.0))

        ax = axes[1][0]
        offsets, width = _offsets(len(names))
        fractions = {
            n: tuple(
                np.where(small, np.nan, _ratio(sur[n][k], gt))
                for k in ("capped", "raw")
            )
            for n in names
        }
        finite = [v for c, r in fractions.values() for v in r if np.isfinite(v)]
        hi = max(1.25, min(3.0, max(finite, default=1.0) * 1.08))
        for name, off in zip(names, offsets, strict=True):
            capped, raw = fractions[name]
            _capped_bars(ax, x + off, capped, raw, width, colors[name], 0.0, hi)
        for i in np.flatnonzero(small):
            ax.text(
                i,
                0.5 * hi,
                "ground-truth capacity too small",
                rotation=90,
                ha="center",
                va="center",
                fontsize=8,
                color=MUTED_TEXT,
            )
        ax.axhline(1.0, color=GROUND_TRUTH_COLOR, linestyle="--", linewidth=1.0)
        ax.set_ylim(0.0, hi)
        ax.set_ylabel("Fraction of ground-truth capacity")
        ax.set_title("Capacity kept by each surrogate")
        _set_categories(ax, [str(d) for d in degrees], small, rotation=0)
        ax.set_xlabel("Total degree $i + j$")
        handles = [Patch(color=colors[n], label=n) for n in names]
        handles += [
            Line2D(
                [],
                [],
                color=GROUND_TRUTH_COLOR,
                linestyle="--",
                label="ground-truth level (1)",
            ),
            _excess_patch(),
        ]
        ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(1.01, 0.0))
        fig.suptitle(title, fontsize=12)
        fig.tight_layout()
        return _save(fig, path)


def level_means(records: Sequence[RPLRecord]) -> dict[str, dict[str, dict]]:
    """
    Per level and surrogate, the means over feasible outputs of capped and
    raw retention, and over feasible tasks of capped and raw integrals.

    Returns:
        ``{level: {surrogate: {"retention_capped", "retention",
        "integral_norm_capped", "integral_norm"}}}``; NaN where a level has
        no feasible output.
    """
    sums: dict[str, dict[str, dict[str, list[float]]]] = {}
    for r in records:
        cell = sums.setdefault(r.level, {}).setdefault(
            r.surrogate,
            {
                k: []
                for k in (
                    "retention_capped",
                    "retention",
                    "integral_norm_capped",
                    "integral_norm",
                )
            },
        )
        for k, ok in enumerate(r.feasible_outputs):
            if ok:
                cell["retention"].append(r.retention[k])
                if r.retention_capped:
                    cell["retention_capped"].append(r.retention_capped[k])
        if r.feasible:
            cell["integral_norm"].append(r.integral_norm)
            cell["integral_norm_capped"].append(r.integral_norm_capped)

    def mean(values: list[float]) -> float:
        finite = [v for v in values if np.isfinite(v)]
        return float(np.mean(finite)) if finite else math.nan

    return {
        level: {s: {k: mean(v) for k, v in cell.items()} for s, cell in by_s.items()}
        for level, by_s in sums.items()
    }


def plot_summary(records: Sequence[RPLRecord], title: str, path: str) -> str:
    """
    Mean retention (top) and mean normalized offloading integral (bottom)
    per level and surrogate, over feasible targets.

    Args:
        records: Records of one dataset and response variant, all levels.
        title: Figure title.
        path: Output PNG file.
    """
    means = level_means(records)
    levels = [lv for lv in LEVELS if lv in means]
    names = surrogate_order(r.surrogate for r in records)
    colors = surrogate_colors(names)
    x = np.arange(len(levels))
    offsets, width = _offsets(len(names))

    def column(name: str, key: str) -> list[float]:
        return [means[lv].get(name, {}).get(key, math.nan) for lv in levels]

    with matplotlib.style.context(STYLE), matplotlib.rc_context(RC):
        fig, axes = _new_figure(max(7.0, 1.2 * len(levels) + 3.0), 7.5, rows=2)
        ax = axes[0][0]
        finite = [v for n in names for v in column(n, "retention") if np.isfinite(v)]
        hi = max(1.25, min(3.0, max(finite, default=1.0) * 1.08))
        lo = max(-0.5, min([0.0, *[v - 0.05 for v in finite]]))
        for name, off in zip(names, offsets, strict=True):
            _capped_bars(
                ax,
                x + off,
                column(name, "retention_capped"),
                column(name, "retention"),
                width,
                colors[name],
                lo,
                hi,
            )
        ax.axhline(1.0, color=GROUND_TRUTH_COLOR, linestyle="--", linewidth=1.0)
        ax.set_ylim(lo, hi)
        ax.set_ylabel("Mean retention $R^2_{sur} / R^2_{gt}$")
        ax.set_title("Retention ratio by level (feasible targets)")
        _set_categories(
            ax, [f"Level {lv}" for lv in levels], [False] * len(levels), rotation=0
        )
        handles = [Patch(color=colors[n], label=n) for n in names]
        handles += [
            Line2D(
                [],
                [],
                color=GROUND_TRUTH_COLOR,
                linestyle="--",
                label="ground-truth level (1)",
            ),
            _excess_patch(),
        ]
        ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(1.01, 0.0))

        ax = axes[1][0]
        for name, off in zip(names, offsets, strict=True):
            _clipped_bars(
                ax,
                x + off,
                column(name, "integral_norm_capped"),
                width,
                0.0,
                1.05,
                color=colors[name],
                edgecolor="white",
                linewidth=0.6,
            )
            ax.scatter(
                x + off,
                column(name, "integral_norm"),
                marker="_",
                s=(width * 140) ** 2 / 4,
                color=GROUND_TRUTH_COLOR,
                linewidths=1.5,
                zorder=3,
            )
        ax.set_ylim(0.0, 1.05)
        ax.set_ylabel(r"Mean normalized integral $\bar{I}$")
        ax.set_title("Offloading integral by level (feasible tasks)")
        _set_categories(
            ax, [f"Level {lv}" for lv in levels], [False] * len(levels), rotation=0
        )
        handles = [Patch(color=colors[n], label=f"{n} (capped)") for n in names]
        handles.append(
            Line2D(
                [],
                [],
                color=GROUND_TRUTH_COLOR,
                marker="_",
                linestyle="none",
                markersize=12,
                markeredgewidth=1.5,
                label="raw",
            )
        )
        ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(1.01, 0.0))
        fig.suptitle(title, fontsize=12)
        fig.tight_layout()
        return _save(fig, path)


def write_table(records: Iterable[RPLRecord], path: str) -> str:
    """
    Write one CSV row per record and target output with the readout and
    integral values the figures show.

    Args:
        records: Records to tabulate.
        path: Output CSV file.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="", encoding="ascii") as f:
        writer = csv.DictWriter(f, fieldnames=TABLE_COLUMNS)
        writer.writeheader()
        for r in records:
            for k, out in enumerate(r.outputs):
                writer.writerow(
                    {
                        "dataset": r.dataset,
                        "variant": r.variant,
                        "surrogate": r.surrogate,
                        "level": r.level,
                        "family": r.family,
                        "target": r.target,
                        "output": out,
                        "feasible": r.feasible_outputs[k],
                        "r2_gt": r.r2_gt[k],
                        "r2_sur": r.r2_sur[k],
                        "retention": r.retention[k],
                        "retention_capped": (
                            r.retention_capped[k] if r.retention_capped else ""
                        ),
                        "r2_final": r.r2_final[k],
                        "integral_norm_capped": r.integral_norm_capped,
                        "integral_norm": r.integral_norm,
                        "control_zero_integral_norm_capped": (
                            r.control_zero_integral_norm_capped
                        ),
                        "control_shuffled_integral_norm_capped": (
                            r.control_shuffled_integral_norm_capped
                        ),
                    }
                )
    logger.info("wrote %s", path)
    return path


def plot_records(
    records: Sequence[RPLRecord],
    out_dir: str,
    feasibility_cutoff: float = 0.1,
) -> list[str]:
    """
    Draw every figure for every dataset and response variant in ``records``.

    Per (dataset, variant) and level there is a readout figure (R^2 and
    retention) and an offloading-integral figure; Levels 2, 4 and 5 also get
    the multiplier trajectories, and Level CS gets the capacity spectrum in
    place of the per-target figures. A summary figure covers all levels.

    Args:
        records: Records to draw.
        out_dir: Directory for the PNG files; created when absent.
        feasibility_cutoff: Reference line of the readout figures.

    Returns:
        Paths of the files written.
    """
    os.makedirs(out_dir, exist_ok=True)
    groups: OrderedDict[tuple[str, str], list[RPLRecord]] = OrderedDict()
    for r in records:
        groups.setdefault((r.dataset, r.variant), []).append(r)
    paths = []
    for (dataset, variant), recs in groups.items():
        prefix = _label(f"{dataset}_{variant}" if variant else dataset)
        heading = f"{dataset} ({variant})" if variant else dataset
        for level, family_name in LEVELS.items():
            lv = [r for r in recs if r.level == level]
            if not lv:
                continue
            name = f"Level {level} ({family_name})"
            base = os.path.join(out_dir, f"{prefix}_L{level}")
            if level == "CS":
                paths.append(
                    plot_capacity(
                        lv,
                        f"{heading}: {name}",
                        f"{base}_capacity.png",
                        feasibility_cutoff,
                    )
                )
                continue
            paths.append(
                plot_readout(
                    lv, f"{heading}: {name}", f"{base}_readout.png", feasibility_cutoff
                )
            )
            paths.append(
                plot_offloading(lv, f"{heading}: {name}", f"{base}_offloading.png")
            )
            if level in ("2", "4", "5"):
                paths.append(
                    plot_lambda(
                        lv,
                        f"{heading}: {name}, capped "
                        r"$\lambda_t$",
                        f"{base}_lambda.png",
                    )
                )
        paths.append(
            plot_summary(
                recs,
                f"{heading}: summary",
                os.path.join(out_dir, f"{prefix}_summary.png"),
            )
        )
    return paths


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Draw figures from RPL records.")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--out-dir", default=None, help="default: RUN/figures")
    p.add_argument("--feasibility-cutoff", type=float, default=0.1)
    p.add_argument("--log-level", default="INFO")
    args = p.parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper()),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    records = RecordLog(os.path.join(args.run_dir, "rpl", "records.jsonl")).read()
    if not records:
        logger.warning("no records in %s", args.run_dir)
        return 1
    out_dir = args.out_dir or os.path.join(args.run_dir, "figures")
    write_table(records, os.path.join(args.run_dir, "rpl", "records.csv"))
    plot_records(records, out_dir, args.feasibility_cutoff)
    # The example figures also need fit_job's datasets and responses.
    from .example_plots import plot_run_examples
    from .rpl_job import dataset_ids
    from .run_directory import RunDirectory

    run = RunDirectory(args.run_dir)
    fit = run.read_settings().get("fit")
    if fit is not None:
        plot_run_examples(run, dataset_ids(fit), fit["surrogates"], out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
