"""4-class predictions -> 3-level fatigue stage, plus temporal smoothing."""

from collections import deque

import numpy as np

from src import config


def class_to_stage(class_name):
    key = str(class_name).lower()
    if key not in config.STAGE_OF_CLASS:
        raise ValueError(f"Unknown class {class_name!r}")
    return config.STAGE_OF_CLASS[key]


def stage_label(index):
    return config.STAGES[int(index)]


def indices_to_stages(indices, class_names):
    """Map integer class indices to fatigue stage indices."""
    lookup = np.array([config.STAGE_OF_CLASS[name.lower()] for name in class_names])
    return lookup[np.asarray(indices, dtype=np.int64)]


def names_to_stages(names):
    return np.array([class_to_stage(name) for name in names], dtype=np.int64)


def smooth_stages(stages, window=5):
    """Majority vote over a sliding window so stage changes do not flicker."""
    stages = list(stages)
    if window <= 1 or not stages:
        return np.asarray(stages, dtype=np.int64)

    smoothed = []
    history = deque(maxlen=window)
    for stage in stages:
        history.append(int(stage))
        smoothed.append(max(set(history), key=history.count))
    return np.asarray(smoothed, dtype=np.int64)
