"""Audio8 R7-D inference using the v2 training feature order, without chart labels."""

import itertools
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.fft import irfft, rfft
from scipy.ndimage import median_filter
from scipy.signal import find_peaks
from scipy.special import expit, softmax

from .audio_analysis import AudioAnalysisError
from .chart import MAX_SONG_BEATS, MAX_SONG_SECONDS

RATE, SIZE, STEP = 44100, 4096, 1024
WIN = np.hanning(SIZE + 1)[:-1].astype("f")
SMALL = np.hanning(2048).astype("f")


def read_pcm(path):
    path = Path(path).resolve(strict=True)
    p = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-xerror",
            "-threads",
            "1",
            "-protocol_whitelist",
            "file",
            "-i",
            str(path),
            "-map",
            "0:a:0",
            "-vn",
            "-ac",
            "2",
            "-ar",
            "44100",
            "-t",
            str(MAX_SONG_SECONDS),
            "-f",
            "f32le",
            "pipe:1",
        ],
        timeout=90,
        capture_output=True,
        check=True,
    )
    pcm = np.frombuffer(p.stdout, "<f4").reshape(-1, 2)
    if (
        not RATE // 2 <= len(pcm) <= MAX_SONG_SECONDS * RATE
        or not np.isfinite(pcm).all()
    ):
        raise ValueError("duration or PCM out of range")
    return pcm


@lru_cache(maxsize=1)
def filters():
    # All-In-One 1.1.0: madmom log filterbank with unique discrete center bins.
    a, b = 12 * np.log2(np.array([30, 17000]) / 440)
    bins = np.unique(
        np.rint(440 * 2 ** (np.arange(np.ceil(a), np.floor(b) + 1) / 12) * 2048 / RATE)
    ).astype(int)
    assert len(bins) == 83
    bank = np.zeros((1024, 81), "f")
    for j, (left, c, r) in enumerate(zip(bins, bins[1:], bins[2:])):
        bank[left:c, j] = np.arange(c - left) / (c - left)
        bank[c:r, j] = np.arange(r - c, 0, -1) / (r - c)
    return bank / bank.sum(0)


def log_spec(x):
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, 1024), 2048)[::441]
    frames = frames[: (len(x) + 440) // 441]
    spec = np.empty((len(frames), 81), "f")
    for i in range(0, len(frames), 1024):
        mag = np.abs(rfft(frames[i : i + 1024] * SMALL)[:, :1024])
        spec[i : i + len(mag)] = np.log10(1 + mag @ filters())
    return spec


@lru_cache(maxsize=4)
def comb(lo, hi):
    # Harmonic salience, 1/2-semitone steps. Exclude drum stem.
    midi = np.arange(lo, hi, 0.5, dtype="f")
    bins = 440 * 2 ** ((midi - 69) / 12) * SIZE / RATE
    weights = np.zeros((256, len(midi)), "f")
    for k, w in enumerate([1, 0.55, 0.36, 0.26, 0.18, 0.14], 1):
        idx = k * bins
        i = idx.astype(int)
        keep = (i >= 2) & (i < 255)
        for d in (0, 1):
            weights[i[keep] + d, np.where(keep)[0]] += w * (
                1 - np.abs(idx[keep] - (i[keep] + d))
            )
    return midi, weights


def pitch(mag, stem):
    midi, template = comb(28, 65) if stem == 0 else comb(40, 90)
    h = np.sqrt(mag[:, :256]) @ template
    peak = h.max(1)
    strength = peak / (np.sqrt(np.sum(h * h, axis=1)) + 1e-5)
    tonal = peak / (np.median(peak) + 1e-5)
    conf = np.clip((strength - 0.115) * 5, 0, 1) * np.clip(tonal * 2, 0, 1)
    return np.column_stack([midi[np.argmax(h, axis=1)], conf])


def separate(pcm, nets):
    # 44.1 kHz stereo, periodic Hann. Predict 4 joint masks before mono downmix.
    n = len(pcm)
    nf = (n + STEP - 1) // STEP + 3
    padded = np.pad(pcm.T, ((0, 0), (3 * STEP, nf * STEP - n)))
    frames = np.lib.stride_tricks.sliding_window_view(padded, SIZE, axis=1)[:, ::STEP]
    signals = np.zeros((4, (nf + 3) * STEP), "f")
    pitches = np.zeros((nf, 3, 2), "f")
    err = 0.0
    for i in range(0, nf, 512):
        block = frames[:, i : i + 512]
        k = block.shape[1]
        stft = rfft(block * WIN)
        x = np.zeros((2, 1, 512, 1024), "f")
        x[:, 0, :k] = np.abs(stft[:, :, :1024])
        est = np.stack([net.run(None, {"x": x})[0][:, 0, :k] for net in nets])
        power = est**2 + 2.5e-11
        masks = power / power.sum(axis=0, keepdims=True)
        err = max(err, float(np.max(np.abs(masks.sum(axis=0) - 1))))
        for s, mask in enumerate(masks):
            y = np.empty((k, 2049), np.complex64)
            y[:, :1024] = (stft[:, :, :1024] * mask).mean(axis=0)
            y[:, 1024:] = (stft[:, :, 1024:] * mask.mean(-1, keepdims=True)).mean(
                axis=0
            )
            if s != 1:
                pitches[i : i + k, (0, 2, 3).index(s)] = pitch(np.abs(y), s)
            wav = irfft(y) * WIN / 1.5
            for j in range(4):
                signals[s, (i + j) * STEP : (i + j + k) * STEP] += wav[
                    :, j * STEP : (j + 1) * STEP
                ].ravel()
    signals = signals[:, 3 * STEP : 3 * STEP + n]
    ref = pcm.mean(axis=1)
    rel = float(
        np.sqrt(np.mean((signals.sum(0) - ref) ** 2) / (np.mean(ref**2) + 1.0e-12))
    )
    if not (err < 1e-5 and rel < 0.0001 and np.isfinite(signals).all()):
        raise ValueError(("stem reconstruction mismatch", err, rel))
    return signals, pitches, rel


def norm(x):
    return np.clip((x - x.mean(0)) / np.maximum(x.std(0), 1e-5), -6, 6)


def descriptors(spectra, pitches):
    parts, melody = [], []
    bands = np.array_split(np.arange(81), [10, 43])
    volumes = np.mean(spectra, axis=2)
    total = volumes.sum(0) + 1e-5
    for s, x in enumerate(spectra):
        flux = np.maximum(0, np.diff(x, axis=0, prepend=x[:1]))
        voice = norm(volumes[s])
        on = norm(flux.mean(1))
        peaks = np.zeros(len(x))
        loc = find_peaks(on, height=0.4, distance=3, prominence=0.35)[0]
        peaks[loc] = 1
        parts.extend(
            [
                voice,
                *(norm(flux[:, b].mean(1)) for b in bands),
                on,
                peaks,
                volumes[s] / total,
            ]
        )
        if s == 1:
            continue
        idx = np.rint((np.arange(len(x)) * 441 + STEP) / STEP).astype(int)
        note, conf = pitches[np.minimum(len(pitches) - 1, idx), (0, 2, 3).index(s)].T
        c = median_filter(conf, 5) * np.clip(
            volumes[s] / (0.12 * np.median(volumes[s]) + 1e-5), 0, 1
        )
        p = median_filter(note, 7)
        left = p - np.r_[np.repeat(p[0], 8), p[:-8]]
        right = np.r_[p[8:], np.repeat(p[-1], 8)] - p
        strength = np.minimum(c, np.r_[np.zeros(8), c[:-8]])
        delta = np.clip(left / 12, -1, 1) * strength
        attack = (np.maximum(0, on) * c).clip(0, 4)
        held = (np.abs(left) < 1) * strength
        melody.extend(
            [
                (p - 60) / 24 * c,
                c,
                delta.clip(0),
                (-delta).clip(0),
                (left * right < -0.5) * strength,
                attack,
                held,
            ]
        )
    return np.column_stack(parts), np.column_stack(melody)


def analyze(pcm, nets, planner):
    signals, pitches, _ = separate(pcm, nets)
    spectra = np.stack([log_spec(sig) for sig in signals])
    del signals
    a, b = descriptors(spectra, pitches)
    n = len(a)
    # Keep the training padding for short clips. Bound activation memory for long songs.
    # Each cut has 32 s of context on either side for the largest attention dilation.
    blocks = []
    for lo in range(0, n, 18000):
        hi = min(lo + 18000, n)
        start, stop = max(0, lo - 3200), min(n, hi + 3200)
        z = spectra[:, start:stop]
        if z.shape[1] < 8000:
            z = np.pad(z, ((0, 0), (0, 8000 - z.shape[1]), (0, 0)))
        section, func = planner.run(["section", "function"], {"features": z[None]})
        keep = slice(lo - start, hi - start)
        blocks.append((func[0, :, keep].T, section[0, keep]))
    prob = softmax(np.concatenate([p for p, _ in blocks]), axis=-1)
    bounds = expit(np.concatenate([s for _, s in blocks]))
    if prob.shape != (n, 10) or not all(
        np.isfinite(f).all() for f in [a, b, prob, bounds]
    ):
        raise AudioAnalysisError("R7-D 段落识别失败。")
    return {
        "onset": a.astype("e"),
        "pitch": b.astype("e"),
        "structure": prob.astype("e"),
        "boundary": bounds.astype("e"),
        "samples": len(pcm),
    }


def extract(path, nets, planner):
    try:
        return analyze(read_pcm(path), nets, planner)
    except (subprocess.SubprocessError, OSError, ValueError) as exc:
        raise AudioAnalysisError(
            "R7-D 无法分析音频，请检查音源或尝试其他版本。"
        ) from exc


TIMES = (5, 10, 20, 30, 60)
WIDTH = {"A": 40, "B": 61, "C": 104, "D": 112}


def sample(x, idx):
    u = np.clip(idx, 0, len(x) - 1)
    item = np.floor(u).astype(np.int64)
    return (
        x[item] + (x[np.minimum(item + 1, len(x) - 1)] - x[item]) * (u - item)[:, None]
    )


def song_structure(prob, boundary):
    n = len(prob)
    # Average probabilities across a predicted segment, keep distributions as well as classes.
    loc = find_peaks(boundary, height=0.05, distance=430, prominence=0.025)[0]
    edges = np.r_[0, loc[(loc > 90) & (loc < n - 90)], n]
    groups = np.stack(
        [prob[item:h].mean(axis=0) for item, h in itertools.pairwise(edges)]
    )
    tags = groups.argmax(1)
    nums = np.array([sum(tags[: j + 1] == t) for j, t in enumerate(tags)])
    last = np.array([int(t not in tags[j + 1 :]) for j, t in enumerate(tags)])
    return edges, groups, tags, nums, last


def timeline(feat, seconds, bpm):
    # Absolute times refer to the whole recording, not just the 8-bar crop.
    a, b, p, bound = (
        feat[k].astype("f") for k in ("onset", "pitch", "structure", "boundary")
    )
    duration = int(feat["samples"]) / RATE
    ind = seconds * 100
    near = np.rint(ind).astype(int).clip(0, len(a) - 1)
    peaks = np.maximum.reduce(
        [a[(near + delta).clip(0, len(a) - 1), 5::7] for delta in (-1, 0, 1)]
    )
    aa = np.column_stack(
        [
            sample(a, ind),
            peaks,
            sample(a[:, 4::7], ind - 2),
            sample(a[:, 4::7], ind + 2),
        ]
    )
    bb = sample(b, ind)
    edges, _, tags, nums, last = song_structure(p, bound)
    seg = np.searchsorted(edges[1:], near, side="right")
    pos = (ind - edges[seg]) / 100
    left = (edges[seg + 1] - ind) / 100
    remain = duration - seconds
    phase = 2 * np.pi * (pos * bpm / 240) / 4
    cc = np.column_stack(
        [
            p[near],
            np.eye(10)[tags[seg]],
            bound[near],
            seconds / duration,
            np.log1p(np.maximum(seconds, 0)) / 5,
            np.log1p(np.maximum(remain, 0)) / 5,
            np.full(len(ind), np.log1p(duration) / 5),
            *[seconds <= n + 1e-8 for n in TIMES],
            *[remain <= n + 1e-8 for n in TIMES],
            pos / (pos + left),
            pos / 30,
            left / 30,
            np.clip(left * bpm / 60, 0, 16) / 16,
            np.minimum(nums[seg], 5) / 5,
            last[seg],
            np.cos(phase),
            np.sin(phase),
        ]
    )
    z = np.column_stack([aa, bb, cc]).astype("f")
    z[(seconds < 0) | (seconds >= duration)] = 0
    if z.shape[1] != WIDTH["C"] or not np.isfinite(z).all():
        raise ValueError("invalid timeline")
    return z


def repeats(z):
    # Four-bar phrases aligned within a song, matched to earlier non-overlapping phrases.
    bars = len(z) // 48
    matches = np.full(bars, -1, int)
    sim = np.zeros(bars, "f")
    count = np.zeros(bars, "f")
    if bars < 8:
        return matches, sim, count
    a = z[: bars * 48, :28].reshape(bars, 16, 3, 4, 7)
    b = z[: bars * 48, WIDTH["A"] : WIDTH["B"]].reshape(bars, 16, 3, 3, 7)
    pulse = a[:, :, :, :, 4].max(2)
    tonal = b[:, :, :, :, [0, 2, 3]].mean(2)
    envelope = a[:, :, :, :, [0, 6]].mean(2)
    desc = np.column_stack(
        [
            pulse.reshape(bars, -1) * 0.35,
            tonal.reshape(bars, -1) * 2,
            envelope.reshape(bars, -1),
        ]
    )
    desc -= desc.mean(0)
    n = bars - 3
    phrase = np.column_stack([desc[i : i + n] for i in range(4)])
    phrase /= np.maximum(np.linalg.norm(phrase, axis=1, keepdims=True), 1e-5)
    score = phrase @ phrase.T
    for j in range(4, n):
        prior = score[j, : j - 3]
        q = int(np.argmax(prior))
        if prior[q] < 0.47:
            continue
        for k in range(4):
            if prior[q] > sim[j + k]:
                sim[j + k] = prior[q]
                matches[j + k] = q + k
                count[j + k] = min(4, 1 + count[q + k])
    return matches, sim, count


def side_inputs(feat, chart, first_pass):
    """Use track time for position features, clip time for chart and frozen predictions."""
    dur = int(feat["samples"]) / RATE
    start = chart.song_start - chart.offset
    # Include the final partial bar for phrase matching. Padding after the requested
    # chart is visible only to the placement network, never to the note decoder.
    # The offset is configurable. Never allocate an unbounded phrase matrix.
    if start >= dur or start + chart.duration <= 0:
        raise AudioAnalysisError("所选拍段与原曲没有重叠，请检查偏移和拍数。")
    bars = max(
        chart.measures,
        int(np.ceil(min(MAX_SONG_BEATS // 4, chart.position_at(dur - start)))),
    )
    n = bars * 48
    tick = np.arange(n)
    if chart.beat_bpms or chart.bar_bpms:
        edges = np.arange(0, n + 1, 12)
        seconds = np.array([chart.seconds_at(i / 48) for i in edges])
        t = start + np.interp(tick, edges, seconds)
        bpm = np.repeat(60 / np.diff(seconds), 12)
    else:
        bpm = chart.bpm
        t = start + tick * 5 / bpm
    x = timeline(feat, t, bpm)
    idx, sim, num = repeats(x)
    d = np.zeros((bars, 48, 8), dtype="f")
    rows = np.flatnonzero((idx >= 0) & (np.arange(bars) < chart.measures))
    if len(rows):
        prev = first_pass()
        d[rows, :, :4] = np.column_stack(
            [
                np.ones(len(rows)),
                sim[rows],
                np.log1p(rows - idx[rows]) / 5,
                num[rows] / 4,
            ]
        )[:, None, :]
        d[rows, :, 4:] = prev.reshape(-1, 48, 4)[idx[rows]]
    d = d.reshape(-1, 8)
    d[(t < 0) | (t >= dur)] = 0
    return np.column_stack([x, d])
