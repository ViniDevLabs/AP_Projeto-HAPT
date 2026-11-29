"""Figuras estáticas das faixas de atividades e dos sinais originais."""

import itertools
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from har.audit import BASIC_ACTIVITIES

COLORS = ("#e1e6ec", "#1d70a2", "#d66f2d", "#04977c", "#b24670", "#ddab22", "#7a58a8", "#8594ad")
LABELS = ("Sem rótulo ou previsão", *BASIC_ACTIVITIES, "Transição anotada")


def _draw_band(axis, labels: NDArray[np.int16], start: int, frequency: int) -> None:
    changes = np.flatnonzero(np.diff(labels)) + 1
    edges = np.concatenate(([0], changes, [len(labels)]))
    for first, stop in itertools.pairwise(edges):
        axis.broken_barh(
            [((start + first) / frequency, (stop - first) / frequency)], (0.05, 0.9),
            facecolors=COLORS[labels[first]],
        )
    axis.set(ylim=(0, 1), yticks=[])


def plot_timeline(
    path: Path, annotated: NDArray[np.int16], assigned: NDArray[np.int16], frequency: int,
    model: str, title: str, *, bounds: tuple[int, int] | None = None,
    markers: list[tuple[int, str]] | None = None, signals: NDArray[np.float32] | None = None,
) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.patches import Patch
    from matplotlib.ticker import MaxNLocator

    start, stop = bounds if bounds is not None else (0, len(annotated))
    actual = np.minimum(annotated[start:stop], 7)
    predictions = assigned[start:stop]
    heights = [1, 1] if signals is None else [0.6, 0.6, 1.8, 1.8]
    figure = Figure(figsize=(12.1, 3.5 if signals is None else 7), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(len(heights), 1, sharex=True, gridspec_kw={"height_ratios": heights})
    figure.suptitle(title, fontsize=15, fontweight="bold")
    _draw_band(axes[0], actual, start, frequency)
    _draw_band(axes[1], predictions, start, frequency)
    axes[0].set_ylabel("HAPT\nanotado", rotation=0, ha="right", va="center")
    axes[1].set_ylabel(model, rotation=0, ha="right", va="center")

    if signals is not None:
        time = np.arange(start, stop) / frequency
        for axis, channels, units in zip(axes[2:], ((0, 1, 2), (3, 4, 5)), ("Aceleração (g)", "Giroscópio (rad/s)"), strict=True):
            for coordinate, channel, color in zip("XYZ", channels, ("#1d70a2", "#b24670", "#047358"), strict=True):
                axis.plot(time, signals[start:stop, channel], color=color, label=coordinate, linewidth=1.1)
            axis.set_ylabel(units)
            axis.grid(alpha=0.2)
            axis.legend(loc="upper right", ncols=3, fontsize=8)

    if markers:
        axes[0].set_title(
            " · ".join(f"{name} {sample / frequency:.2f} s" for sample, name in markers), fontsize=10,
        )
        for sample, _ in markers:
            for axis in axes:
                axis.axvline(sample / frequency, color="#182433", linestyle="--", linewidth=1.1)
    axes[-1].set(xlabel="Tempo na gravação (s)", xlim=(start / frequency, stop / frequency))
    axes[-1].xaxis.set_major_locator(MaxNLocator(nbins=9))
    visible = np.union1d(actual, predictions)
    legend = [Patch(facecolor=COLORS[label], label=LABELS[label]) for label in visible]
    figure.legend(handles=legend, loc="outside lower center", ncols=min(len(legend), 4), frameon=False, fontsize=9)
    figure.savefig(str(path), dpi=155, facecolor="white")
