import math
import tempfile
import unittest
import wave
from dataclasses import replace
from importlib import import_module
from pathlib import Path

import numpy as np
from test_chart import SCHEMA, defaults
from test_first8 import ROOT, chart_module, first8

audio_analysis = import_module(f"{ROOT.name}.audio_analysis")


def _click(
    sr: int, duration: float = 0.045, freq: float = 180.0, bright: float = 0.0
) -> np.ndarray:
    n = max(1, round(sr * duration))
    t = np.arange(n, dtype=np.float64) / sr
    env = np.exp(-t * 55.0)
    wave_sig = np.sin(2.0 * math.pi * freq * t)
    if bright > 0:
        rng = np.random.default_rng(7)
        wave_sig = wave_sig + bright * rng.standard_normal(n)
    return (wave_sig * env).astype(np.float32)


def _render_pulse_track(
    *,
    sr: int,
    duration: float,
    events: list[tuple[float, float, float, float]],
) -> np.ndarray:
    pcm = np.zeros(round(duration * sr), dtype=np.float32)
    for time_sec, amp, freq, bright in events:
        start = round(time_sec * sr)
        if start < 0 or start >= len(pcm):
            continue
        pulse = amp * _click(sr, freq=freq, bright=bright)
        stop = min(len(pcm), start + len(pulse))
        pcm[start:stop] += pulse[: stop - start]
    return np.clip(pcm, -1.0, 1.0)


class AudioAnalysisTests(unittest.TestCase):
    def test_detects_bpm_from_periodic_pulses(self):
        sr = audio_analysis.ANALYSIS_SAMPLE_RATE
        for target_bpm in (150.0, 160.0, 166.0, 180.0, 185.0):
            with self.subTest(target_bpm=target_bpm):
                beat_sec = 60.0 / target_bpm
                events = [
                    (0.2 + i * beat_sec, 0.85 if i % 4 == 0 else 0.55, 160.0, 0.25)
                    for i in range(36)
                ]
                pcm = _render_pulse_track(
                    sr=sr, duration=0.2 + 36 * beat_sec, events=events
                )
                result = audio_analysis.analyze_pcm(pcm, sr, bpm=None)
                self.assertTrue(result.bpm_detected)
                self.assertEqual(result.bpm, target_bpm)
                self.assertAlmostEqual(result.offset, -0.2, delta=0.015)

    def test_aligns_offset_and_extends_beats_for_long_audio(self):
        sr = audio_analysis.ANALYSIS_SAMPLE_RATE
        bpm = 180.0
        beat_sec = 60.0 / bpm
        lead_silence = 0.45
        total_beats = 48  # 16 seconds > 32-beat single window
        events = [
            (lead_silence + i * beat_sec, 0.8 if i % 4 == 0 else 0.5, 200.0, 0.2)
            for i in range(total_beats)
        ]
        duration = lead_silence + total_beats * beat_sec + 0.1
        pcm = _render_pulse_track(sr=sr, duration=duration, events=events)
        result = audio_analysis.analyze_pcm(pcm, sr, bpm=bpm)

        self.assertFalse(result.bpm_detected)
        self.assertEqual(result.bpm, bpm)
        self.assertAlmostEqual(result.offset, -lead_silence, delta=0.06)
        self.assertGreaterEqual(result.beats, 46)
        self.assertLessEqual(result.beats, 50)
        self.assertEqual(len(result.bar_pressures), (result.beats + 3) // 4)

    def test_different_sections_receive_different_pressures(self):
        sr = audio_analysis.ANALYSIS_SAMPLE_RATE
        bpm = 180.0
        beat_sec = 60.0 / bpm
        events: list[tuple[float, float, float, float]] = []
        # Bars 0..3 (16 beats): quiet, sparse, low frequency (intro)
        for beat in range(0, 16, 2):
            events.append((beat * beat_sec, 0.12, 130.0, 0.02))
        # Bars 4..7 (16 beats): medium energy, steady quarter notes (verse)
        for beat in range(16, 32):
            events.append((beat * beat_sec, 0.45, 220.0, 0.15))
        # Bars 8..11 (16 beats): loud, dense 8th/16th bright hits (chorus)
        for step in range(32 * 2, 48 * 2):
            events.append((step * 0.5 * beat_sec, 0.92, 320.0, 0.65))

        pcm = _render_pulse_track(sr=sr, duration=48 * beat_sec + 0.1, events=events)
        result = audio_analysis.analyze_pcm(pcm, sr, bpm=bpm)

        self.assertGreaterEqual(len(result.bar_pressures), 12)
        intro = result.bar_pressures[:4]
        chorus = result.bar_pressures[8:12]
        self.assertIn("low", intro)
        self.assertIn("high", chorus)
        self.assertNotEqual(set(intro), set(chorus))

    def test_detects_triplet_subdivision_versus_straight_sixteenth(self):
        sr = audio_analysis.ANALYSIS_SAMPLE_RATE
        bpm = 160.0
        beat_sec = 60.0 / bpm
        # Clear triplet rhythm (3 hits per beat)
        triplet_events = [
            ((beat + sub / 3.0) * beat_sec, 0.75 if sub == 0 else 0.55, 240.0, 0.25)
            for beat in range(16)
            for sub in range(3)
        ]
        triplet_pcm = _render_pulse_track(
            sr=sr, duration=16 * beat_sec + 0.1, events=triplet_events
        )
        triplet = audio_analysis.analyze_pcm(triplet_pcm, sr, bpm=bpm)
        self.assertEqual(triplet.subdivision, "12")
        self.assertTrue(all(role == "triplet" for role in triplet.bar_rhythm_roles))
        triplet_hard = audio_analysis.analyze_pcm(
            triplet_pcm, sr, bpm=bpm, difficulty_constant=9.5
        )
        self.assertIn(triplet_hard.subdivision, ("12", "24"))

        # Straight 16th rhythm (4 hits per beat)
        straight_events = [
            ((beat + sub / 4.0) * beat_sec, 0.75 if sub == 0 else 0.5, 240.0, 0.25)
            for beat in range(16)
            for sub in range(4)
        ]
        straight_pcm = _render_pulse_track(
            sr=sr, duration=16 * beat_sec + 0.1, events=straight_events
        )
        straight = audio_analysis.analyze_pcm(straight_pcm, sr, bpm=bpm)
        self.assertEqual(straight.subdivision, "16")

    def test_handles_silent_and_rejects_too_short_audio(self):
        sr = audio_analysis.ANALYSIS_SAMPLE_RATE
        silent = np.zeros(sr * 2, dtype=np.float32)
        result = audio_analysis.analyze_pcm(silent, sr, bpm=180.0)
        self.assertEqual(result.offset, 0.0)
        self.assertTrue(all(p == "low" for p in result.bar_pressures))

        with self.assertRaises(audio_analysis.AudioAnalysisError):
            audio_analysis.analyze_pcm(np.zeros(100, dtype=np.float32), sr, bpm=180.0)

    def test_decode_wav_file_end_to_end(self):
        sr = 16000
        bpm = 180.0
        beat_sec = 60.0 / bpm
        pcm = _render_pulse_track(
            sr=sr,
            duration=6.0,
            events=[(i * beat_sec, 0.7, 200.0, 0.2) for i in range(18)],
        )
        with tempfile.TemporaryDirectory() as directory:
            wav_path = Path(directory) / "sample.wav"
            with wave.open(str(wav_path), "wb") as handle:
                handle.setparams((1, 2, sr, 0, "NONE", "not compressed"))
                handle.writeframes(np.rint(pcm * 32767).astype("<i2").tobytes())
            analysis = audio_analysis.analyze_audio(wav_path, bpm=bpm)
            self.assertEqual(analysis.bpm, bpm)
            self.assertGreaterEqual(analysis.beats, 16)

    def test_extended_generation_across_multiple_windows_and_bar_pressures(self):
        config = defaults(SCHEMA)
        config["chart"].update(
            bpm=180.0, beats=56, course="Oni", level=8, difficulty_constant=8.5
        )
        config["model"].update(seed=42, subdivision="16")
        chart = chart_module.ChartRequest.from_config(config, ROOT, [])
        bar_pressures = ("low",) * 4 + ("mid",) * 4 + ("high",) * 6
        options = first8.GenerationOptions.from_config(
            config, chart, allow_extended=True, bar_pressures=bar_pressures
        )
        model = first8.FirstEightModel()
        first_run = model.generate(chart, options)
        second_run = model.generate(chart, options)

        self.assertEqual(first_run, second_run)
        self.assertEqual(first_run["beats"], 56)
        self.assertEqual(len(first_run["bars"]), 14)
        self.assertGreater(first_run["hits"], 0)
        for bar in first_run["bars"]:
            self.assertRegex(bar, r"^[0-4]{16}$")

        # Switching section pressures changes generated output under the same seed.
        alt_options = replace(options, bar_pressures=("high",) * 4 + ("low",) * 10)
        alt_run = model.generate(chart, alt_options)
        self.assertNotEqual(alt_run["bars"], first_run["bars"])

    def test_multi_section_song_assigns_distinct_rhythms_and_exceeds_sixteenth(self):
        sr = audio_analysis.ANALYSIS_SAMPLE_RATE
        bpm = 180.0
        beat_sec = 60.0 / bpm
        events: list[tuple[float, float, float, float]] = []
        # Bars 0..3 (beats 0..15): quiet sparse quarter/eighth intro
        for beat in range(16):
            events.append((beat * beat_sec, 0.16, 140.0, 0.03))
        # Bars 4..7 (beats 16..31): straight 16th verse
        for beat in range(16, 32):
            for sub in (0.0, 0.25, 0.5, 0.75):
                events.append(
                    ((beat + sub) * beat_sec, 0.48 if sub == 0 else 0.36, 220.0, 0.18)
                )
        # Bars 8..11 (beats 32..47): triplet bridge (12th)
        for beat in range(32, 48):
            for sub in (0.0, 1.0 / 3.0, 2.0 / 3.0):
                events.append(
                    ((beat + sub) * beat_sec, 0.58 if sub == 0 else 0.45, 260.0, 0.25)
                )
        # Bars 12..15 (beats 48..63): high-energy rapid 24th/mixed climax
        for beat in range(48, 64):
            for sub in (0.0, 1.0 / 6.0, 2.0 / 6.0, 3.0 / 6.0, 4.0 / 6.0, 5.0 / 6.0):
                events.append(
                    ((beat + sub) * beat_sec, 0.92 if sub == 0 else 0.76, 340.0, 0.65)
                )

        pcm = _render_pulse_track(sr=sr, duration=64 * beat_sec + 0.15, events=events)
        analysis = audio_analysis.analyze_pcm(pcm, sr, bpm=bpm, difficulty_constant=9.6)

        self.assertGreaterEqual(len(analysis.bar_subdivisions), 16)
        # Intro is sparser than climax, bridge uses triplet/24th, climax breaks past 16th.
        self.assertLessEqual(max(analysis.bar_subdivisions[:3]), 16)
        self.assertTrue(
            any(
                role in ("triplet", "stream24")
                for role in analysis.bar_rhythm_roles[8:12]
            )
        )
        self.assertTrue(any(sub > 16 for sub in analysis.bar_subdivisions[12:16]))
        self.assertGreaterEqual(len(set(analysis.bar_rhythm_roles)), 3)

        # Feed analyzed multi-section plan into real Transformer model and verify mixed TJA bars.
        config = defaults(SCHEMA)
        config["chart"].update(
            bpm=bpm,
            beats=analysis.beats,
            course="Oni",
            level=9,
            difficulty_constant=9.6,
        )
        config["model"].update(seed=17, subdivision="auto")
        chart = chart_module.ChartRequest.from_config(config, ROOT, [])
        options = first8.GenerationOptions.from_config(
            config,
            chart,
            allow_extended=True,
            bar_pressures=analysis.bar_pressures,
            bar_styles=analysis.bar_styles,
            bar_subdivisions=analysis.bar_subdivisions,
            bar_rhythm_roles=analysis.bar_rhythm_roles,
        )
        result = first8.FirstEightModel().generate(chart, options)
        self.assertTrue(any(len(bar) > 16 for bar in result["bars"]))
        self.assertGreater(len({len(bar) for bar in result["bars"]}), 1)

    def test_const_8_low_pressure_section_keeps_sixteenth_grid_instead_of_eighth_lock(
        self,
    ):
        sr = audio_analysis.ANALYSIS_SAMPLE_RATE
        bpm = 170.0
        beat_sec = 60.0 / bpm
        events: list[tuple[float, float, float, float]] = []
        # Bars 0..3: gentle quarter/eighth intro (low energy, non-silent)
        for beat in range(16):
            events.append((beat * beat_sec, 0.22, 160.0, 0.05))
            if beat % 2 == 0:
                events.append(((beat + 0.5) * beat_sec, 0.16, 170.0, 0.04))
        # Bars 4..11: energetic verse & chorus
        for beat in range(16, 48):
            for sub in (0.0, 0.25, 0.5, 0.75):
                events.append(
                    (
                        (beat + sub) * beat_sec,
                        0.85 if beat >= 32 else 0.55,
                        280.0,
                        0.45 if beat >= 32 else 0.20,
                    )
                )

        pcm = _render_pulse_track(sr=sr, duration=48 * beat_sec + 0.1, events=events)
        at_8 = audio_analysis.analyze_pcm(pcm, sr, bpm=bpm, difficulty_constant=8.0)
        self.assertIn("low", at_8.bar_pressures[:4])
        # At difficulty 8.0, low-pressure intro should stay on 16th grid rather than locking to 8th.
        self.assertTrue(all(sub >= 16 for sub in at_8.bar_subdivisions[:4]))
        self.assertNotIn("eighth", at_8.bar_rhythm_roles[:4])

        at_4 = audio_analysis.analyze_pcm(pcm, sr, bpm=bpm, difficulty_constant=4.0)
        self.assertTrue(all(sub <= 8 for sub in at_4.bar_subdivisions[:4]))
