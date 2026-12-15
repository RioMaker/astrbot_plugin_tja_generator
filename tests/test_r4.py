import tempfile
import unittest
import wave
from dataclasses import replace
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import numpy as np
from test_audio8 import audio8
from test_audio_analysis import _render_pulse_track, audio_analysis
from test_first8 import ROOT, chart_module, first8
from test_releases import releases

video = import_module(f"{ROOT.name}.video")
SR = audio_analysis.ANALYSIS_SAMPLE_RATE


def changing_rhythm(rates, *, lead=0.2, voice=False, division=1):
    times = lead + np.r_[0, np.cumsum(60 / np.asarray(rates))]
    events = [
        (
            t + (times[i + 1] - t) * k / division,
            (0.6 if i % 4 == 0 else 0.38) if k == 0 else 0.15,
            110 if k == 0 else 230,
            0.12 if k == 0 else 0.08,
        )
        for i, t in enumerate(times[:-1])
        for k in range(division)
    ]
    pcm = _render_pulse_track(sr=SR, duration=times[-1] + 0.05, events=events)
    if voice:
        # A louder, pitched voice-like interference with vibrato and late attacks.
        u = np.arange(int(SR * 0.23)) / SR
        for i, t in enumerate(times[:-1]):
            phase = (290 + i % 7 * 29) * u + 4 * np.sin(17 * u)
            sound = np.sin(np.pi * u / 0.23) ** 0.6 * sum(
                np.sin(2 * np.pi * j * phase) / j for j in range(1, 5)
            )
            start = round(SR * (t + 0.105 + 0.036 * np.sin(i)))
            n = min(len(sound), len(pcm) - start)
            pcm[start : start + n] += 0.55 * sound[:n]
    return pcm, times


def chart_for(analysis):
    return chart_module.ChartRequest(
        "audio",
        "",
        "R4",
        "Oni",
        8,
        analysis.bpm,
        analysis.offset,
        analysis.beats,
        "pulse.wav",
        False,
        ROOT / "pulse.wav",
        bar_bpms=analysis.bar_bpms,
        beat_bpms=analysis.beat_bpms,
    )


class AccentTests(unittest.TestCase):
    def test_guards_both_sides_across_windows_and_preserves_eighth_groups(self):
        ticks = np.array([360, 366, 372, 381, 384, 387, 408, 410, 432, 438])
        notes = np.array([3, 3, 4, 3, 4, 3, 4, 3, 4, 3])
        out = audio8.resize_notes(
            ticks, notes, ticks * 5 / 240, np.ones(10), np.zeros((10, 3)), "bold"
        )
        self.assertEqual(out.tolist(), [3, 3, 4, 1, 2, 1, 2, 1, 4, 3])

    def test_attacks_and_repeated_patterns_can_promote_without_quota(self):
        ticks = np.array([0, 6, 48, 54, 132, 162])
        notes = np.ones(6, int)
        onsets = np.zeros((6, 3))
        logits = np.array([-0.5, -4, -1.35, -4, -1.4, -4])

        def accents():
            return audio8.resize_notes(
                ticks, notes, ticks / 36, logits, onsets, "natural"
            )

        self.assertEqual(accents().tolist(), [3, 1, 3, 1, 1, 1])
        onsets[4] = [4, 0, 4]
        self.assertEqual(accents()[4], 3)
        logits[0] = -4
        self.assertEqual(accents()[2], 1)

    def test_all_styles_preserve_r2_timing_and_color(self):
        self.check_color_base(releases.STABLE, releases.ADAPTIVE)

    def test_all_styles_preserve_r3_timing_and_color(self):
        self.check_color_base(releases.EXPERIMENTAL, releases.ADAPTIVE_GRU)

    def check_color_base(self, base, adaptive):
        pcm, _ = changing_rhythm([165] * 20 + [195] * 24, division=2)
        analysis = audio_analysis.analyze_pcm(
            pcm, SR, follow_tempo=True, fixed_beats=43
        )
        chart = chart_for(analysis)
        original_model = audio8.AudioEightModel(base)
        r4 = audio8.AudioEightModel(adaptive)
        for grid, style in ((16, "balanced"), (24, "stamina"), (48, "complex")):
            opts = first8.GenerationOptions("mid", style, grid, 8.5, 17, audio_pcm=pcm)
            original = original_model.generate(chart, opts)
            old = "".join(original["bars"])
            big = set()
            for mode in ("off", "restrained", "natural", "bold"):
                option = replace(opts, big_style=mode)
                result = r4.generate(chart, option)
                self.assertEqual(result, r4.generate(chart, option))
                current = "".join(result["bars"])
                pairs = [(x, y) for x, y in zip(old, current, strict=True) if x != "0"]
                self.assertEqual(
                    result["changed_hits"],
                    [i for i, (x, y) in enumerate(pairs) if x != y],
                )
                small = str.maketrans("34", "12")
                self.assertEqual(current.translate(small), old.translate(small))
                self.assertEqual(result["big_before"], old.count("3") + old.count("4"))
                self.assertEqual(
                    result["big_changed"], sum(x != y for x, y in zip(current, old))
                )
                selected = {i for i, char in enumerate(current) if char in "34"}
                self.assertTrue(big <= selected)
                self.assertEqual(result["big_after"], len(selected))
                if mode == "off":
                    self.assertFalse(selected)
                big = selected


class BeatTrackingTests(unittest.TestCase):
    def test_fractional_tempo_keeps_first_and_last_beat_aligned(self):
        pcm, times = changing_rhythm([166.5] * 160, lead=0.41)
        for follow in (False, True):
            with self.subTest(follow=follow):
                chart = chart_for(
                    audio_analysis.analyze_pcm(pcm, SR, follow_tempo=follow)
                )
                self.assertEqual(chart.beats, 160)
                self.assertAlmostEqual(chart.bpm, 166.5, delta=0.02)
                self.assertIsNone(chart.beat_bpms)
                self.assertEqual(len(set(chart.bar_bpms)), 1)
                actual = [chart.seconds_at(i / 4) - chart.offset for i in range(160)]
                np.testing.assert_allclose(actual, times[:-1], atol=0.012)

    def test_slightly_louder_eighths_do_not_move_the_phase(self):
        for lead in (0, 0.41, 1.133):
            pcm = _render_pulse_track(
                sr=SR,
                duration=lead + 48 * 60 / 168,
                events=[
                    (lead + (i + slot) * 60 / 168, 0.6 if slot else 0.5, 150, 0.15)
                    for i in range(48)
                    for slot in (0, 0.5)
                ],
            )
            for follow in (False, True):
                with self.subTest(lead=lead, follow=follow):
                    info = audio_analysis.analyze_pcm(pcm, SR, follow_tempo=follow)
                    self.assertAlmostEqual(info.offset, -lead, delta=0.012)
                    self.assertEqual(set(info.bar_bpms), {168})

    def test_confirmed_jump_inside_measure_keeps_both_tempos(self):
        for start, end, change in ((150, 200, 18), (180, 140, 17), (140, 210, 19)):
            with self.subTest(start=start, end=end, change=change):
                pcm, times = changing_rhythm([start] * change + [end] * (40 - change))
                chart = chart_for(
                    audio_analysis.analyze_pcm(pcm, SR, follow_tempo=True)
                )
                self.assertEqual(chart.beats, 40)
                self.assertIsNotNone(chart.beat_bpms)
                self.assertAlmostEqual(chart.bpm_at((change - 1) / 4), start, delta=0.1)
                self.assertAlmostEqual(chart.bpm_at(change / 4), end, delta=0.1)
                actual = [chart.seconds_at(i / 4) - chart.offset for i in range(41)]
                np.testing.assert_allclose(actual, times, atol=0.01)
                tja = chart.render_tja(["1111"] * chart.measures)
                self.assertEqual(tja.count("#BPMCHANGE"), 1)
                prefix, suffix = tja.split("#BPMCHANGE")
                self.assertTrue(prefix.endswith("," + "\n" + "1" * (change % 4) + "\n"))
                self.assertEqual(suffix.splitlines()[1], "1" * (4 - change % 4) + ",")
                self.assertEqual(tja.count(","), chart.measures)

    def test_no_mid_bar_tempo_change_from_one_late_hit_or_a_dropout(self):
        tempo = import_module(f"{ROOT.name}.tempo")
        times = 0.25 + np.arange(32) * 0.375
        supported = np.ones(32, bool)
        times[14] += 0.075
        bars, per_beat = tempo._fit_tempos(times, 32, supported)
        self.assertIsNone(per_beat)
        self.assertEqual(set(bars), {160})
        times[14:] = 0.25 + 14 * 0.375 + np.arange(18) * 0.30
        supported[12:17] = False
        _, per_beat = tempo._fit_tempos(times, 32, supported)
        self.assertIsNone(per_beat)

    def test_sub_bar_change_with_compact_bars_scroll_and_partial_tail(self):
        chart = chart_module.ChartRequest(
            "audio",
            "",
            "test",
            "Oni",
            8,
            150,
            -0.2,
            7,
            "pulse.wav",
            False,
            beat_bpms=(150, 150, 200, 200, 200, 120, 120),
            hit_scrolls=(1, 1.5, 1),
        )
        bars = ["12", "2"]
        tja = chart.render_tja(bars)
        self.assertIn(
            "#START\n10\n#BPMCHANGE 200\n#SCROLL 1.5\n2\n#SCROLL 1\n0,\n"
            "#MEASURE 3/4\n2\n#BPMCHANGE 120\n00,\n#END",
            tja,
        )
        self.assertIn("00\n#BPMCHANGE 200\n00,", chart.blank_tja())
        self.assertAlmostEqual(chart.duration, 2.7)
        for p, t in (
            (0, 0),
            (0.5, 0.8),
            (1, 1.4),
            (1.25, 1.7),
            (1.75, 2.7),
            (2.25, 3.7),
        ):
            self.assertAlmostEqual(chart.seconds_at(p), t)
            self.assertAlmostEqual(chart.position_at(t), p)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "hits.wav"
            with patch.object(video, "_load_hit_sample", return_value=np.ones(1)):
                video._write_hit_track(path, chart, bars, 6)
            with wave.open(str(path)) as stream:
                track = np.frombuffer(stream.readframes(stream.getnframes()), "<i2")
            np.testing.assert_array_equal(
                np.flatnonzero(track),
                np.rint((video.LEAD_IN + np.array([0, 0.8, 1.4])) * video.SAMPLE_RATE),
            )

    def test_ramp_jump_and_offbeat_voice_keep_original_pulse(self):
        for rates, voice, division in (
            ([150] * 16 + [200] * 24, False, 1),
            ([180] * 24 + [140] * 24, True, 1),
            (np.linspace(135, 221, 64), False, 1),
            (np.linspace(222, 135, 64), True, 1),
            ([140] * 24 + [180] * 24, False, 3),
        ):
            with self.subTest(start=rates[0], end=rates[-1]):
                pcm, times = changing_rhythm(rates, voice=voice, division=division)
                chart = chart_for(
                    audio_analysis.analyze_pcm(pcm, SR, follow_tempo=True)
                )
                self.assertGreater(len(set(chart.bar_bpms)), 1)
                self.assertLessEqual(abs(chart.beats - len(rates)), 1)
                actual = [
                    chart.seconds_at(i / 4) - chart.offset for i in range(len(rates))
                ]
                np.testing.assert_allclose(actual, times[:-1], atol=0.035)

    def test_stable_tracks_silence_and_explicit_bpm_do_not_change_tempo(self):
        for rate, division, voice, lead in (
            (120, 2, False, 0.2),
            (240, 1, False, 0.18),
            (180, 1, True, 0.2),
        ):
            pcm, _ = changing_rhythm(
                [rate] * 48, division=division, voice=voice, lead=lead
            )
            info = audio_analysis.analyze_pcm(pcm, SR, follow_tempo=True)
            self.assertEqual(set(info.bar_bpms), {rate})
            self.assertAlmostEqual(info.offset, -lead, delta=0.015)
        silent = audio_analysis.analyze_pcm(np.zeros(SR * 5), SR, follow_tempo=True)
        self.assertEqual(set(silent.bar_bpms), {160})
        pcm, _ = changing_rhythm([150] * 16 + [200] * 24)
        manual = audio_analysis.analyze_pcm(pcm, SR, follow_tempo=True, bpm=171.5)
        self.assertEqual(set(manual.bar_bpms), {171.5})
        self.assertFalse(manual.bpm_detected)
        capped = audio_analysis.analyze_pcm(pcm, SR, follow_tempo=True, max_beats=19)
        self.assertEqual((capped.beats, len(capped.bar_bpms)), (19, 5))

    def test_tja_audio_and_video_use_one_clock_including_partial_measure(self):
        chart = chart_module.ChartRequest(
            "audio",
            "",
            "R4",
            "Oni",
            8,
            150,
            -0.2,
            10,
            "pulse.wav",
            False,
            bar_bpms=(150, 200, 200),
        )
        bars = ["1000", "2000", "12"]
        tja = chart.render_tja(bars)
        self.assertEqual(tja.count("#BPMCHANGE"), 1)
        self.assertIn("1000,\n#BPMCHANGE 200\n2000,\n#MEASURE 2/4\n12,", tja)
        self.assertAlmostEqual(chart.duration, 3.4)
        for pos, t in ((0, 0), (1, 1.6), (2, 2.8), (2.25, 3.1), (2.5, 3.4)):
            self.assertAlmostEqual(chart.seconds_at(pos), t)
            self.assertAlmostEqual(chart.position_at(t), pos)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "hits.wav"
            with patch.object(video, "_load_hit_sample", return_value=np.ones(1)):
                video._write_hit_track(path, chart, bars, 6)
            with wave.open(str(path)) as stream:
                track = np.frombuffer(stream.readframes(stream.getnframes()), "<i2")
            np.testing.assert_array_equal(
                np.flatnonzero(track),
                np.rint(
                    (video.LEAD_IN + np.array([0, 1.6, 2.8, 3.1])) * video.SAMPLE_RATE
                ),
            )

    def test_inference_windows_sample_actual_audio_time(self):
        pcm, _ = changing_rhythm([150] * 18 + [200] * 22)
        chart = chart_for(audio_analysis.analyze_pcm(pcm, SR, follow_tempo=True))
        self.assertIsNotNone(chart.beat_bpms)
        opts = first8.GenerationOptions("mid", "balanced", 16, 8, 17, audio_pcm=pcm)
        model = audio8.AudioEightModel(releases.ADAPTIVE)
        with patch.object(
            audio8, "features_at_ticks", wraps=audio8.features_at_ticks
        ) as sample:
            result = model.generate(chart, opts)
        self.assertEqual(sample.call_count, 2)
        for i, call in enumerate(sample.call_args_list):
            for k in (0, 1, 47, 191, 192, 215, 216, 217, 239, 383):
                actual = call.kwargs["times"][k]
                self.assertAlmostEqual(
                    actual, chart.seconds_at(i * 8 + k / 48) - chart.offset
                )
        self.assertGreater(result["bpm_changes"], 0)
        self.assertEqual(result["bpm_changes"], result["tja"].count("#BPMCHANGE"))
