import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
from test_audio8 import audio8, generator
from test_r9 import ROOT, _pulse_pcm, chart_module, first8, releases


class R10Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.chart = chart_module.ChartRequest(
            "audio",
            "",
            "pulse",
            "Oni",
            8,
            180.0,
            0.0,
            32,
            "pulse.wav",
            False,
            audio_path=ROOT / "pulse.wav",
        )
        cls.pcm = _pulse_pcm(180.0, 20.0)
        cls.opt = first8.GenerationOptions(
            "mid",
            "balanced",
            16,
            8.5,
            17,
            temperature=0.75,
            audio_pcm=cls.pcm,
            audio_version="audio8-r10",
            allow_extended=True,
        )
        cls.net = audio8.AudioEightModel(releases.PHRASE)
        cls.mel = audio8.features(cls.pcm)

    def test_only_an_explicit_request_uses_the_trial(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            service = generator.ChartGenerator(base)
            catalog = service.switch("audio8-r8", "audio8-r2")
            trial = next(
                m for m in catalog["versions"] if m["id"] == self.opt.audio_version
            )
            self.assertTrue(trial["test_only"])
            self.assertEqual(trial["hashes"]["joint"], releases.JOINT_MASKED.joint)
            self.assertEqual(trial["hashes"]["rhythm"], releases.RHYTHM_LM.rhythm)
            path = base / "audio8-selection.json"
            pinned = path.read_bytes()
            default = replace(self.opt, audio_version=None)
            before = service.generate(self.chart, default)
            result = service.generate(self.chart, self.opt)
            self.assertEqual(result["model_version"], trial["id"])
            self.assertGreater(result["hits"], 0)
            self.assertEqual(service.generate(self.chart, self.opt), result)
            with self.assertRaisesRegex(chart_module.ChartConfigError, "R10"):
                service.switch(trial["id"], "audio8-r8")
            self.assertEqual(path.read_bytes(), pinned)
            self.assertEqual(service.generate(self.chart, default), before)
            self.assertEqual(
                generator.ChartGenerator(base).audio_release, releases.RHYTHM_LM
            )
            # Even an external edit with valid hashes cannot activate a trial on restart.
            path.write_text(
                json.dumps({"version": trial["id"], "hashes": trial["hashes"]}), "utf8"
            )
            restored = generator.ChartGenerator(base)
            self.assertFalse(restored.audio_release.test_only)
            self.assertTrue(restored.catalog()["warning"])

    def test_hash_failure_does_not_replace_the_active_release(self):
        self.net.check_optional_files()
        self.net.verify()
        self.assertEqual(self.net._joint.get_providers(), ["CPUExecutionProvider"])
        invalid = replace(releases.PHRASE, phrase_recipe="0" * 64)
        with self.assertRaisesRegex(ValueError, "乐句配置"):
            audio8.AudioEightModel(invalid).check_optional_files()

    def test_tempo_changes_and_partial_tail_use_real_audio_only(self):
        chart = replace(self.chart, beats=45, beat_bpms=(180.0,) * 31 + (160.0,) * 14)
        out = self.net.generate_features(self.mel, chart, self.opt)
        self.assertIn("#BPMCHANGE", out["tja"])
        self.assertIn("#MEASURE 1/4", out["tja"])
        self.assertEqual(out["bpm_changes"], 1)
        self.assertEqual(len(out["bars"]), 12)
        self.assertTrue(any(ch != "0" for ch in "".join(out["bars"][8:])))
        self.assertEqual(sum(len(b) for b in out["bars"]), 45 * 4)
        partial = replace(self.chart, beats=7, offset=2 / 3)
        cut = self.net.generate_features(
            audio8.features(self.pcm[: 4 * 7350]), partial, self.opt
        )
        cells = "".join(cut["bars"])
        self.assertEqual(cells[:8], "0" * 8)
        self.assertEqual(cells[24:], "0" * 4)

    def test_window_join_keeps_color_but_drops_unsafe_accents(self):
        chart = replace(self.chart, beats=45)
        left, right = np.zeros((2, 384), np.int8)
        left[-3] = 3
        right[0] = 4
        with patch.object(self.net._phrases, "_refine", side_effect=[left, right]):
            result = self.net.generate_features(self.mel, chart, self.opt)
        self.assertEqual(result["bars"][7][-1] + result["bars"][8][0], "12")
        self.assertEqual(result["hits"], 2)

    def test_grid_restrictions_and_size_controls(self):
        natural = self.net.generate_features(self.mel, self.chart, self.opt)
        for style in ("off", "restrained", "bold"):
            out = self.net.generate_features(
                self.mel, self.chart, replace(self.opt, big_style=style)
            )
            as_small = str.maketrans("34", "12")
            self.assertEqual(
                "".join(out["bars"]).translate(as_small),
                "".join(natural["bars"]).translate(as_small),
            )
            if style == "off":
                self.assertEqual(out["big_after"], 0)
        for grid in (4, 8):
            out = self.net.generate_features(
                self.mel, self.chart, replace(self.opt, subdivision=grid)
            )
            self.assertTrue(all(len(b) == grid for b in out["bars"]))
            self.assertEqual(out["hits"], sum(c != "0" for c in "".join(out["bars"])))
        with self.assertRaisesRegex(chart_module.ChartConfigError, "R10"):
            self.net.generate_features(
                self.mel, self.chart, replace(self.opt, subdivision=12)
            )
