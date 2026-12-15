"""Lyric coverage follows astrbot_plugin_song's automatic clip selection."""

import re

import numpy as np

from .audio_analysis import ANALYSIS_SAMPLE_RATE

REFERENCE_START = 60
_TIME = re.compile(r"\[(\d{1,4}):(\d{1,2}(?:\.\d+)?)\]")
_CREDIT = re.compile(
    r"^(作词|作曲|作词作曲|编曲|词曲|制作人|监制|出品|录音|混音|母带|吉他|贝斯|鼓|键盘|和声|"
    r"弦乐|词|曲|OP|SP|lyrics|composer|arranger|producer)\s*[:：]",
    re.IGNORECASE,
)
_INSTRUMENTAL = re.compile(
    r"前奏|间奏|尾奏|纯音乐(?:[，, ]*请欣赏)?|intro|interlude|instrumental|outro",
    re.IGNORECASE,
)


def lyric_times(text: str) -> list[float]:
    stamps = set()
    for line in text.splitlines():
        line = line.strip().lstrip("\ufeff")
        times = []
        while match := _TIME.match(line):
            times.append(int(match[1]) * 60 + float(match[2]))
            line = line[match.end() :].lstrip()
        if (
            times
            and any(c.isalnum() for c in line)
            and not _CREDIT.match(line)
            and not _INSTRUMENTAL.fullmatch(line.strip(" ()（）[]【】.!。！…"))
        ):
            stamps.update(times)
    return sorted(stamps)


def _by_lyrics(stamps, preferred, duration, last):
    # LRC only marks onsets. Estimate at most four seconds per line so that
    # a long instrumental break never counts as a single sustained verse.
    candidates = {preferred}
    spans = []
    for stamp in stamps:
        if stamp >= last + duration:
            break
        candidates.add(min(last, max(0, int(stamp) - 1)))
        if spans and stamp <= spans[-1][1]:
            spans[-1] = (spans[-1][0], stamp + 4)
        else:
            spans.append((stamp, stamp + 4))
    best_score = None
    best_start = None
    for start in candidates:
        end = start + duration
        overlap = [
            (max(start, a), min(end, b)) for a, b in spans if a < end and b > start
        ]
        if not overlap:
            continue
        covered = sum(b - a for a, b in overlap)
        intro = overlap[0][0] - start
        outro = end - overlap[-1][1]
        distance = abs(start - preferred)
        if covered >= duration * 0.6 and intro <= 3 and outro <= 6:
            score = (1, -distance, covered, -start)
        else:
            score = (0, covered - intro / 2, -distance, -start)
        if best_score is None or score > best_score:
            best_score, best_start = score, start
    return best_start


def clip_start(pcm: np.ndarray, seconds: int, lyrics: str) -> int:
    """Use the recording's actual duration. Instrumentals can use the same pipeline."""
    rate = ANALYSIS_SAMPLE_RATE
    total = len(pcm) // rate
    last = total - seconds
    if last <= 0:
        return 0
    preferred = min(REFERENCE_START, last)
    start = _by_lyrics(lyric_times(lyrics), preferred, seconds, last)
    if start is not None:
        return start

    # No timed vocals. Prefer a consistently audible window near the reference,
    # with limited gain for isolated loud beats.
    frames = pcm[: total * rate].reshape(total, rate)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    normal = max(float(np.percentile(rms, 85)), float(rms.max()) * 0.1, 1e-5)
    levels = np.minimum(1, rms / normal)
    scores = np.convolve(levels, np.ones(seconds) / seconds, mode="valid")
    distance = np.abs(np.arange(last + 1) - preferred)
    return int(np.argmax(scores - 0.12 * distance / (distance + seconds)))
