"""Fatigue progression curve over a simulated driving session."""

import matplotlib.pyplot as plt
import numpy as np

from src import config

STAGE_SCORE = {0: 0.0, 1: 0.5, 2: 1.0}


def session_fatigue_index(stages, fps=5, window_seconds=60):
    """Average fatigue score per time window.

    stages: per-frame fatigue stage (0 alert, 1 mild, 2 severe).
    fps: assumed sampling rate of the frame sequence.
    """
    if fps <= 0 or window_seconds <= 0:
        raise ValueError("fps and window_seconds must be positive")

    window = max(1, int(round(fps * window_seconds)))
    scores = np.asarray([STAGE_SCORE[int(s)] for s in stages], dtype=float)

    values = []
    for start in range(0, len(scores), window):
        chunk = scores[start : start + window]
        if len(chunk) < window * 0.5:
            break
        values.append(float(chunk.mean()))
    return np.asarray(values)


def first_transition(index, threshold, start=0):
    for i in range(start, len(index)):
        if index[i] >= threshold:
            return i
    return None


def plot_progression(
    index,
    output_path=None,
    alert_threshold=0.3,
    severe_threshold=0.6,
    title="Simulated driving session",
):
    index = np.asarray(index, dtype=float)
    minutes = np.arange(1, len(index) + 1)

    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.axhspan(0, alert_threshold, color="#e8f5e9")
    ax.axhspan(alert_threshold, severe_threshold, color="#fff8e1")
    ax.axhspan(severe_threshold, 1.0, color="#ffebee")
    ax.plot(minutes, index, color="#1f4e79", linewidth=2, marker="o", markersize=3)

    mild = first_transition(index, alert_threshold)
    severe = first_transition(index, severe_threshold)

    if mild is not None:
        ax.axvline(mild + 1, color="#ef6c00", linestyle="--", linewidth=1)
        ax.annotate(
            f"Alert -> Mild (min {mild + 1})",
            xy=(mild + 1, index[mild]),
            xytext=(6, 12),
            textcoords="offset points",
            fontsize=8,
            color="#ef6c00",
        )
    if severe is not None:
        ax.axvline(severe + 1, color="#c62828", linestyle="--", linewidth=1)
        ax.annotate(
            f"Mild -> Severe (min {severe + 1})",
            xy=(severe + 1, index[severe]),
            xytext=(6, 12),
            textcoords="offset points",
            fontsize=8,
            color="#c62828",
        )

    ax.set_xlabel("Time (minutes)")
    ax.set_ylabel("Fatigue index")
    ax.set_ylim(0, 1)
    ax.set_xlim(1, len(index))
    ax.set_title(title)
    ax.grid(alpha=0.2)
    fig.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=200)

    return {
        "mild_minute": None if mild is None else mild + 1,
        "severe_minute": None if severe is None else severe + 1,
        "peak_index": float(index.max()) if len(index) else None,
    }
