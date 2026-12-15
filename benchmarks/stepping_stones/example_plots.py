"""
Figures of example inputs and responses: the ground truth next to each
surrogate.

They show what the responses look like, as a complement to the summary
figures of :mod:`stepping_stones.plots`:

- response maps: each electrode's response as a function of the stimulus,
  one row for the ground truth and one per surrogate;
- example stimuli: a few test stimuli in the stimulus plane and the response
  vectors they evoke;
- agreement: surrogate against ground-truth responses on the test stimuli;
- activity (when the dataset has binned counts): spike counts over time
  around the example stimuli, and the mean over all stimuli.

All figures use the same colors per surrogate as the summary figures.
"""

import itertools
import logging
import os
from collections.abc import Mapping

import matplotlib.style
import matplotlib.tri as mtri
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from .dataset import ResponseDataset
from .plots import (
    GROUND_TRUTH,
    GROUND_TRUTH_COLOR,
    MUTED_TEXT,
    RC,
    STYLE,
    _label,
    _new_figure,
    _save,
    surrogate_colors,
    surrogate_order,
)
from .readout import r2
from .run_directory import RunDirectory, group_name

logger = logging.getLogger("stepping_stones.example_plots")

N_ELECTRODES_SHOWN = 4
# Corners of the stimulus plane near which the example stimuli are taken.
EXAMPLE_TARGETS = np.array([[-0.6, -0.6], [0.6, -0.6], [-0.6, 0.6], [0.6, 0.6]])
EXAMPLE_NAMES = ("A", "B", "C", "D")


def example_rows(dataset: ResponseDataset) -> np.ndarray:
    """
    Test rows of four example stimuli, the nearest test stimulus to each
    corner of :data:`EXAMPLE_TARGETS` (first two inputs only).
    """
    test = dataset.test_indices
    xy = dataset.X[test, :2]
    rows = []
    for target in EXAMPLE_TARGETS:
        order = np.argsort(np.linalg.norm(xy - target, axis=1))
        rows.append(int(next(test[i] for i in order if test[i] not in rows)))
    return np.array(rows)


def shown_electrodes(dataset: ResponseDataset) -> np.ndarray:
    """
    Channels with the largest ground-truth response variance, in channel
    order.
    """
    var = dataset.z_gt.var(axis=0)
    return np.sort(np.argsort(-var)[:N_ELECTRODES_SHOWN])


def _windows(dataset: ResponseDataset) -> list[tuple[float, float]]:
    """
    Response windows in ms after the pulse when the response has more than
    one per electrode, else an empty list.
    """
    edges = dataset.header.get("substrate", {}).get("response_edges_ms")
    if not edges or len(edges) < 3:
        return []
    return list(itertools.pairwise(edges))


def _channel_names(dataset: ResponseDataset) -> list[str]:
    """
    A name for each response feature: channel and electrode, and for a
    windowed response, the window.
    """
    ids = dataset.header.get("substrate", {}).get("electrode_ids")
    windows = _windows(dataset)
    if ids is not None and windows:
        return [f"electrode {e}, {a:g}-{b:g} ms" for a, b in windows for e in ids]
    if ids is not None:
        return [f"channel {c} (electrode {e})" for c, e in enumerate(ids)]
    return [f"channel {c}" for c in range(dataset.z_gt.shape[1])]


def _input_labels(dataset: ResponseDataset) -> tuple[str, str]:
    substrate = dataset.header.get("substrate", {})
    if substrate.get("kind") == "LivnCulture":
        e = substrate["electrodes"]
        return (
            f"$x_0$ (pulse on electrode {e[0]})",
            f"$x_1$ (pulse on electrode {e[1]})",
        )
    return ("$x_0$", "$x_1$")


def _subtitle(dataset: ResponseDataset) -> str:
    substrate = dataset.header.get("substrate", {})
    if substrate.get("kind") == "LivnCulture":
        lo, hi = substrate["amplitude_range"]
        sign = "cathodic" if substrate["polarity"] < 0 else "anodic"
        windows = _windows(dataset)
        if windows:
            edges = "-".join(f"{e:g}" for e in substrate["response_edges_ms"])
            response = f"MEA spike counts in windows {edges} ms"
        else:
            response = f"MEA spike count in {substrate['response_ms']:g} ms"
        return (
            f"{substrate['system']}: $x$ sets {sign} pulse amplitudes of "
            f"{lo:g} to {hi:g} $\\mu$A; response = {response}"
        )
    return f"{substrate.get('kind', 'substrate')}: static response per channel"


def kernel_mean(X: np.ndarray, z: np.ndarray, bandwidth: float) -> np.ndarray:
    """
    Responses smoothed over the stimulus plane: at each stimulus, the
    average of all responses weighted by a Gaussian kernel of the distance
    between stimuli (Nadaraya-Watson estimate of the mean response).

    Args:
        X: Stimuli, one row per stimulus; the first two inputs are used.
        z: Responses, one row per stimulus.
        bandwidth: Standard deviation of the kernel, in input units.

    Returns:
        Smoothed responses, the shape of ``z``.
    """
    xy = X[:, :2]
    d2 = ((xy[:, None, :] - xy[None, :, :]) ** 2).sum(axis=-1)
    w = np.exp(-0.5 * d2 / bandwidth**2)
    return (w @ z) / w.sum(axis=1, keepdims=True)


SMOOTHING_BANDWIDTH = 0.2


def plot_response_maps(
    dataset: ResponseDataset, responses: Mapping[str, np.ndarray], path: str
) -> str:
    """
    Each shown electrode's response over the stimulus plane: the ground
    truth in the first row, one surrogate per further row.

    Recorded spike counts vary from trial to trial, so for a dataset with
    binned counts a second row shows the ground truth smoothed over the
    stimulus plane (:func:`kernel_mean`), an estimate of the mean response
    that the surrogates are fitted to. The single-trial row then has its
    own color scale, and the smoothed row and the surrogates share another.
    Otherwise every row of a column shares the ground truth's color scale.

    Args:
        dataset: The dataset (stimuli and ground-truth responses).
        responses: Surrogate responses on every row, by surrogate name.
        path: Output PNG file.
    """
    names = surrogate_order(responses)
    rows = [(GROUND_TRUTH, dataset.z_gt)]
    smoothed = dataset.counts is not None
    if smoothed:
        rows.append(
            (
                f"{GROUND_TRUTH}, smoothed\n($\\sigma$ = {SMOOTHING_BANDWIDTH:g})",
                kernel_mean(dataset.X, dataset.z_gt, SMOOTHING_BANDWIDTH),
            )
        )
    rows += [(n, responses[n]) for n in names]
    channels = shown_electrodes(dataset)
    labels = _channel_names(dataset)
    xlabel, ylabel = _input_labels(dataset)
    tri = mtri.Triangulation(dataset.X[:, 0], dataset.X[:, 1])
    # Row groups that share a color scale within a column.
    groups = [[0], list(range(1, len(rows)))] if smoothed else [list(range(len(rows)))]
    with matplotlib.style.context(STYLE), matplotlib.rc_context(RC):
        # A constrained layout keeps each column's color bars off its
        # neighbor.
        fig = Figure(
            figsize=(3.3 * len(channels) + 1.0, 2.7 * len(rows) + 0.8),
            layout="constrained",
        )
        axes = fig.subplots(len(rows), len(channels), squeeze=False)
        for j, c in enumerate(channels):
            for group in groups:
                values = np.concatenate([rows[i][1][:, c] for i in group])
                lo, hi = np.percentile(values, [1, 99])
                if hi <= lo:
                    hi = lo + 1.0
                for i in group:
                    name, z = rows[i]
                    ax = axes[i][j]
                    image = ax.tripcolor(
                        tri,
                        z[:, c],
                        shading="gouraud",
                        vmin=lo,
                        vmax=hi,
                        cmap="viridis",
                    )
                    ax.set_aspect("equal")
                    ax.set_xticks([-1, 0, 1])
                    ax.set_yticks([-1, 0, 1])
                    ax.grid(False)
                    if i == 0:
                        ax.set_title(labels[c], fontsize=10)
                    if j == 0:
                        ax.set_ylabel(f"{name}\n{ylabel}", fontsize=9)
                    if i == len(rows) - 1:
                        ax.set_xlabel(xlabel, fontsize=9)
                fig.colorbar(
                    image,
                    ax=[axes[i][j] for i in group],
                    shrink=0.6 if len(group) > 1 else 0.9,
                    pad=0.02,
                )
        fig.suptitle(
            f"{dataset.dataset_id}: responses over the stimulus plane\n"
            f"{_subtitle(dataset)}",
            fontsize=11,
        )
        return _save(fig, path)


def plot_example_stimuli(
    dataset: ResponseDataset, responses: Mapping[str, np.ndarray], path: str
) -> str:
    """
    Four test stimuli in the stimulus plane (left) and the response vectors
    they evoke on every electrode: ground truth as bars, surrogates as
    lines.

    Args:
        dataset: The dataset.
        responses: Surrogate responses on every row, by surrogate name.
        path: Output PNG file.
    """
    names = surrogate_order(responses)
    colors = surrogate_colors(names)
    examples = example_rows(dataset)
    n_channels = dataset.z_gt.shape[1]
    xlabel, ylabel = _input_labels(dataset)
    with matplotlib.style.context(STYLE), matplotlib.rc_context(RC):
        fig = _new_figure(14.0, 6.5)[0]
        fig.clf()
        grid = fig.add_gridspec(2, 3, width_ratios=(1.1, 1.0, 1.0))
        ax = fig.add_subplot(grid[:, 0])
        train, test = dataset.train_indices, dataset.test_indices
        ax.scatter(*dataset.X[train, :2].T, s=8, color=MUTED_TEXT, label="training")
        ax.scatter(
            *dataset.X[test, :2].T,
            s=8,
            facecolor="none",
            edgecolor=GROUND_TRUTH_COLOR,
            linewidths=0.6,
            label="test",
        )
        for name, row in zip(EXAMPLE_NAMES, examples, strict=True):
            x0, x1 = dataset.X[row, :2]
            ax.scatter([x0], [x1], s=90, color=GROUND_TRUTH_COLOR, zorder=3)
            ax.annotate(
                name,
                (x0, x1),
                xytext=(6, 6),
                textcoords="offset points",
                fontsize=11,
                fontweight="bold",
            )
        ax.set_xlim(-1.05, 1.05)
        ax.set_ylim(-1.05, 1.05)
        ax.set_aspect("equal")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title("Stimuli")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
        channels = np.arange(n_channels)
        windows = _windows(dataset)
        per_window = n_channels // len(windows) if windows else n_channels
        for k, (name, row) in enumerate(zip(EXAMPLE_NAMES, examples, strict=True)):
            ax = fig.add_subplot(grid[k // 2, 1 + k % 2])
            ax.bar(
                channels,
                dataset.z_gt[row],
                width=0.8,
                color=GROUND_TRUTH_COLOR,
                edgecolor="white",
                linewidth=0.5,
            )
            for n in names:
                ax.plot(
                    channels,
                    responses[n][row],
                    color=colors[n],
                    linewidth=1.5,
                    marker="o",
                    markersize=3.5,
                )
            x0, x1 = dataset.X[row, :2]
            ax.set_title(
                f"{name}: $x$ = ({x0:.2f}, {x1:.2f})",
                fontsize=10,
                pad=14 if windows else 6,
            )
            if windows:
                # Features are grouped by window: all electrodes of the
                # first window, then the second, and so on.
                for w, (a, b) in enumerate(windows):
                    if w:
                        ax.axvline(
                            w * per_window - 0.5, color=MUTED_TEXT, linewidth=0.8
                        )
                    ax.text(
                        (w + 0.5) * per_window - 0.5,
                        1.0,
                        f"{a:g}-{b:g} ms",
                        transform=ax.get_xaxis_transform(),
                        ha="center",
                        va="bottom",
                        fontsize=7,
                        color=MUTED_TEXT,
                    )
                ax.set_xlabel("Response feature (electrode within window)")
            else:
                ax.set_xlabel("Channel")
            ax.set_ylabel("Response")
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        handles = [
            Line2D([], [], color=GROUND_TRUTH_COLOR, linewidth=6, label=GROUND_TRUTH)
        ]
        handles += [
            Line2D([], [], color=colors[n], marker="o", linewidth=1.5, label=n)
            for n in names
        ]
        fig.legend(handles=handles, loc="lower center", ncol=len(handles))
        fig.suptitle(
            f"{dataset.dataset_id}: example stimuli and responses "
            f"(surrogates cross-fitted)\n{_subtitle(dataset)}",
            fontsize=11,
        )
        fig.tight_layout(rect=(0.0, 0.06, 1.0, 1.0))
        return _save(fig, path)


def plot_agreement(
    dataset: ResponseDataset, responses: Mapping[str, np.ndarray], path: str
) -> str:
    """
    Surrogate against ground-truth responses on the test stimuli, all
    channels pooled, one panel per surrogate, with the mean R^2 over
    channels.

    Args:
        dataset: The dataset.
        responses: Surrogate responses on every row, by surrogate name.
        path: Output PNG file.
    """
    names = surrogate_order(responses)
    colors = surrogate_colors(names)
    test = dataset.test_indices
    truth = dataset.z_gt[test]
    lo, hi = float(truth.min()), float(truth.max())
    pad = 0.05 * (hi - lo or 1.0)
    with matplotlib.style.context(STYLE), matplotlib.rc_context(RC):
        fig, axes = _new_figure(4.2 * len(names), 4.4, cols=len(names))
        for ax, n in zip(axes[0], names, strict=True):
            pred = responses[n][test]
            ax.scatter(truth.ravel(), pred.ravel(), s=6, alpha=0.4, color=colors[n])
            ax.plot(
                [lo - pad, hi + pad],
                [lo - pad, hi + pad],
                color=GROUND_TRUTH_COLOR,
                linestyle="--",
                linewidth=1.0,
            )
            # R^2 is undefined on a channel whose test responses are
            # constant (for example an electrode that detects no spikes), so
            # the mean is over the other channels.
            active = truth.var(axis=0) > 0
            scores = r2(truth[:, active], pred[:, active])
            ax.set_title(
                f"{n}\nmean $R^2$ = {np.mean(scores):.2f} "
                f"({int(active.sum())} active channels)",
                fontsize=10,
            )
            ax.set_xlabel("Ground-truth response")
            ax.set_ylabel("Surrogate response")
            ax.set_xlim(lo - pad, hi + pad)
            ax.set_ylim(lo - pad, hi + pad)
            ax.set_aspect("equal")
        fig.suptitle(
            f"{dataset.dataset_id}: surrogate vs ground truth on test stimuli "
            "(cross-fitted)",
            fontsize=11,
        )
        fig.tight_layout()
        return _save(fig, path)


def plot_activity(dataset: ResponseDataset, path: str) -> str:
    """
    Binned spike counts around the example stimuli (top: electrodes against
    time) and the mean count per bin over all stimuli and electrodes
    (bottom), with time measured from stimulus onset.

    Args:
        dataset: A dataset with ``counts`` and ``onsets``.
        path: Output PNG file.
    """
    substrate = dataset.header.get("substrate", {})
    bin_ms = float(substrate.get("bin_ms", 1.0))
    examples = example_rows(dataset)
    counts = dataset.counts
    onset = int(dataset.onsets[0])
    n_bins = counts.shape[1]
    edges = (np.arange(n_bins + 1) - onset) * bin_ms
    vmax = max(1, int(np.percentile(counts[examples], 99.5)))
    with matplotlib.style.context(STYLE), matplotlib.rc_context(RC):
        fig = Figure(figsize=(14.0, 8.0), layout="constrained")
        grid = fig.add_gridspec(2, len(examples), height_ratios=(1.4, 1.0))
        top = []
        for k, (name, row) in enumerate(zip(EXAMPLE_NAMES, examples, strict=True)):
            ax = fig.add_subplot(grid[0, k])
            top.append(ax)
            image = ax.pcolormesh(
                edges,
                np.arange(counts.shape[2] + 1) - 0.5,
                counts[row].T,
                cmap="Greys",
                vmin=0,
                vmax=vmax,
            )
            ax.axvline(0.0, color="#E24A33", linewidth=1.0)
            x0, x1 = dataset.X[row, :2]
            ax.set_title(f"{name}: $x$ = ({x0:.2f}, {x1:.2f})", fontsize=10)
            ax.set_xlabel("Time from onset (ms)")
            if k == 0:
                ax.set_ylabel("Channel")
            ax.grid(False)
        fig.colorbar(image, ax=top, shrink=0.8, pad=0.01, label="Spikes per bin")
        ax = fig.add_subplot(grid[1, :])
        mean = counts.mean(axis=(0, 2))
        # Without a baseline the curve does not stick to y = 0, so the axis
        # keeps a margin and the flat pre-stimulus part stays visible.
        ax.stairs(mean, edges, baseline=None, color=GROUND_TRUTH_COLOR, linewidth=1.5)
        ax.axvline(0.0, color="#E24A33", linewidth=1.0, label="stimulus onset")
        response_ms = float(substrate.get("response_ms", 0.0))
        if response_ms:
            ax.axvspan(
                0.0, response_ms, color="#348ABD", alpha=0.12, label="response window"
            )
        for k, (a, _) in enumerate(_windows(dataset)[1:]):
            ax.axvline(
                a,
                color=MUTED_TEXT,
                linewidth=0.8,
                linestyle=":",
                label="window edges" if k == 0 else None,
            )
        ax.set_xlabel("Time from onset (ms)")
        ax.set_ylabel("Mean spikes per bin\nper channel")
        ax.set_title("Mean over all stimuli and channels")
        ax.legend(loc="upper right")
        fig.suptitle(
            f"{dataset.dataset_id}: ground-truth activity around the stimuli "
            f"({bin_ms:g} ms bins)\n{_subtitle(dataset)}",
            fontsize=11,
        )
        return _save(fig, path)


def plot_examples(
    dataset: ResponseDataset, responses: Mapping[str, np.ndarray], out_dir: str
) -> list[str]:
    """
    Draw every example figure of one dataset into ``out_dir``.

    Args:
        dataset: The dataset.
        responses: Surrogate responses on every row, by surrogate name; may
            be empty, which leaves only the ground truth.
        out_dir: Directory for the PNG files; created when absent.

    Returns:
        Paths of the files written.
    """
    os.makedirs(out_dir, exist_ok=True)
    prefix = os.path.join(out_dir, f"{_label(dataset.dataset_id)}_examples")
    paths = [
        plot_response_maps(dataset, responses, f"{prefix}_maps.png"),
        plot_example_stimuli(dataset, responses, f"{prefix}_stimuli.png"),
    ]
    if responses:
        paths.append(plot_agreement(dataset, responses, f"{prefix}_agreement.png"))
    if dataset.counts is not None and dataset.onsets is not None:
        paths.append(plot_activity(dataset, f"{prefix}_activity.png"))
    return paths


def plot_run_examples(
    run: RunDirectory, dataset_ids: list[str], surrogates: list[str], out_dir: str
) -> list[str]:
    """
    Draw the example figures of every dataset of a run, with the
    cross-fitted responses of each surrogate that ``fit_job`` finished.

    Args:
        run: The run directory.
        dataset_ids: Datasets to draw.
        surrogates: Surrogate names to include where fitted.
        out_dir: Directory for the PNG files.
    """
    done = run.done_groups()
    paths = []
    for did in dataset_ids:
        if not run.has_dataset(did):
            continue
        responses = {
            name: run.load_responses(group_name(name, did), "cross-fitted")
            for name in surrogates
            if group_name(name, did) in done
        }
        paths.extend(plot_examples(run.load_dataset(did), responses, out_dir))
    return paths
