"""Audio8 R4. Decide sizes only after the chosen base has finished recoloring."""

import numpy as np

from .first8 import CELLS


def _phrase_support(ticks, confidence, eligible):
    """Borrow evidence at the same beat of rhythmically similar adjacent bars."""
    bars = np.zeros((int(ticks[-1]) // CELLS + 1, CELLS), bool)
    index = (ticks // CELLS, ticks % CELLS)
    bars[index] = True
    overlap = (bars[1:] & bars[:-1]).sum(axis=1)
    union = (bars[1:] | bars[:-1]).sum(axis=1)
    similar = (overlap >= 2) & (overlap >= 0.65 * union)
    strong = np.zeros_like(bars)
    strong[index] = eligible & (confidence >= -1.7)
    echo = np.zeros_like(bars)
    echo[1:] = similar[:, None] & strong[:-1]
    echo[:-1] |= similar[:, None] & strong[1:]
    return echo[index]


def resize_notes(ticks, notes, seconds, logits, onsets, style):
    """Apply a deterministic threshold to equal-color candidates on the full song.

    Time gaps and tick gaps are both needed: an eighth at 240 and a sixteenth
    at 120 last equally long. Do not force a minimum number of accents per bar.
    """
    small = 1 + (notes - 1) % 2
    if style == "off" or not len(ticks):
        return small
    gaps = np.diff(ticks, prepend=-CELLS, append=ticks[-1] + CELLS)
    nearest = np.minimum(gaps[:-1], gaps[1:])
    intervals = np.diff(seconds, prepend=-np.inf, append=np.inf)
    speed = np.minimum(intervals[:-1], intervals[1:])
    eligible = (nearest > 3) & (speed >= 0.105)

    # The model's input is already standardized per song. Use kick and cymbal
    # attacks more than the vocal midrange. Limit the influence of loud outliers.
    strength = np.clip(onsets, 0, 4) @ np.array([0.5, 0.15, 0.35])
    accent = np.clip(strength - np.median(strength), -1.0, 2.0)
    score = (
        logits
        + 0.38 * accent
        + 0.35 * (nearest >= 12)
        + 0.22 * (gaps[:-1] >= 12)
        + 0.18 * (ticks % 12 == 0)
        + 0.35 * (notes >= 3)
        - 0.65 * np.clip((0.16 - speed) / 0.04, 0, 1)
    )
    score += 0.7 * _phrase_support(ticks, score, eligible)
    threshold = {"restrained": 0.45, "natural": -0.35, "bold": -1.0}[style]
    return small + 2 * (eligible & (score >= threshold))
