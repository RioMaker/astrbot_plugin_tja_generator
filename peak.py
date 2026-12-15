"""Score the hardest continuous four bars, without reading the LEVEL or song length."""

import numpy as np

SPAN = 4
FEATURES = (
    "nps",
    "fast",
    "switch",
    "speed",
    "one_second",
    "two_seconds",
    "chain",
    "log_nps",
    "log_switch",
    "log_one",
    "log_two",
)


def windows(chart, notes, valid=None):
    """One row per consecutive span. Use the exported clock, never join separated bars."""
    n, width = notes.shape
    if n < SPAN:
        return np.empty(0, int), np.empty((0, len(FEATURES)))
    ticks = np.flatnonzero(notes)
    colors = notes.ravel()[ticks] % 2
    times = np.array([chart.seconds_at(t / width) for t in ticks])
    left = np.searchsorted(ticks, np.arange(n + 1) * width)
    fast = np.diff(ticks) <= width // 16
    switch = fast & (colors[1:] != colors[:-1])
    speed = np.clip(0.15 / np.maximum(0.035, np.diff(times)) - 1, 0, 2)
    cumulative = np.vstack(
        [np.zeros(3), np.column_stack((fast, switch, speed)).cumsum(axis=0)]
    )
    ends = [np.searchsorted(times, times + s - 1e-7) for s in (1, 2)]
    starts, values = [], []
    for i in range(n - SPAN + 1):
        if valid is not None and not valid[i : i + SPAN].all():
            continue
        a, b = left[i], left[i + SPAN]
        if a == b:
            continue
        duration = chart.seconds_at(min(i + SPAN, chart.beats / 4)) - chart.seconds_at(
            i
        )
        idx = np.arange(a, b)
        rates = (cumulative[b - 1] - cumulative[a]) / duration
        one, two = [int(np.max(np.minimum(b, end[a:b]) - idx)) for end in ends]
        breaks = np.flatnonzero(~fast[a : b - 1]) + 1
        chain = np.diff(np.r_[0, breaks, b - a]).max()
        starts.append(i)
        nps = (b - a) / duration
        values.append(
            [
                nps,
                *rates,
                one,
                two / 2,
                np.log1p(chain),
                *np.log1p([nps, rates[1], one, two / 2]),
            ]
        )
    return np.asarray(starts, int), np.asarray(values).reshape(-1, len(FEATURES))


def hardest(chart, notes, coefficients, valid=None):
    starts, features = windows(chart, notes, valid)
    if not len(starts):
        return None
    grades = features @ coefficients[1:] + coefficients[0]
    k = int(grades.argmax())
    return int(starts[k]), float(grades[k]), features[k]


def expand(chart, bars):
    """Recover positions after compaction, including partial bars and Swift32."""
    notes = np.zeros((len(bars), 96), np.int8)
    for i, bar in enumerate(bars):
        beats = chart.last_measure_beats if i == len(bars) - 1 else 4
        for j, c in enumerate(bar):
            if c != "0":
                t, rem = divmod(24 * beats * j, len(bar))
                if rem:
                    raise ValueError("Off-grid generated note")
                notes[i, t] = int(c)
    return notes


def annotate(chart, result, coefficients):
    """Measure the finished notes, including any added 32nds."""
    plan = result["calibration"]
    notes = expand(chart, result["bars"])
    start, grade, x = hardest(chart, notes, coefficients)
    plan.update(
        first=start + 1,
        last=start + SPAN,
        peak=round(grade, 4),
        peak_nps=round(float(x[0]), 2),
        nps=round(result["hits"] / chart.duration, 2),
    )
    for row in result["sections"]:
        roles = plan["roles"][row["first"] - 1 : row["last"]]
        if row["hits"]:
            row["role"] = (
                "chorus" if roles.count("chorus") * 2 >= len(roles) else "verse"
            )
