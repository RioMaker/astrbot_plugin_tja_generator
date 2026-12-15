"""R7-D can be installed alongside a pinned legacy release."""

import json
import os
import shutil
import tempfile
import unittest
import wave
from dataclasses import replace
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from test_audio8 import audio8, generator
from test_first8 import ROOT, chart_module, first8
from test_releases import releases

pack = audio8.r7_pack
video = import_module(f"{ROOT.name}.video")
D = releases.R7D
PACK_PATH = Path(os.environ.get("AUDIO8_R7_DIR", ROOT / "dist" / "r7")) / pack.PACK


def request(path):
    return chart_module.ChartRequest(
        "audio", "", "R7", "Oni", 8, 180, 0, 32, "pulse.wav", False, audio_path=path
    )


class R7RegistryTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)
        self.service = generator.ChartGenerator(self.path)
        self.file = self.path / "audio8-selection.json"

    def test_no_pack_preserves_legacy_pin_and_scores(self):
        saved = self.service.switch("audio8-r6", "audio8-r2")
        self.assertNotIn(D.id, [r["id"] for r in saved["versions"]])
        self.assertNotIn(D.id, saved["test_benchmark"]["versions"])
        before = self.file.read_bytes()
        with self.assertRaisesRegex(chart_module.ChartConfigError, pack.PACK):
            self.service.switch(D.id, "audio8-r6")
        self.assertEqual(self.file.read_bytes(), before)
        self.assertEqual(self.service.catalog(), saved)

    def test_corrupt_pack_never_switches_or_discards_the_saved_choice(self):
        path = self.path / pack.PACK
        with ZipFile(path, "w") as archive:
            for name in pack.GRAPHS:
                archive.writestr(name, b"damaged")
        with patch.object(pack, "dependencies"), patch.object(pack, "_session") as load:
            with self.assertRaisesRegex(chart_module.ChartConfigError, "校验失败"):
                self.service.switch(D.id, "audio8-r2")
            self.assertFalse(self.file.exists())
            self.assertEqual(self.service.audio_release, releases.STABLE)
            self.file.write_text(
                json.dumps({"version": D.id, "hashes": D.describe()["hashes"]}), "utf-8"
            )
            saved = self.file.read_bytes()
            restored = generator.ChartGenerator(self.path).catalog()
            self.assertEqual(restored["active"], "audio8-r1")
            self.assertTrue(restored["warning"])
            self.assertEqual(saved, self.file.read_bytes())
            load.assert_not_called()

    def test_pinned_models_and_rendered_version(self):
        model = audio8.AudioEightModel(D)
        placement, color, run = model._runtime
        self.assertEqual(placement.get_inputs()[0].shape, [1, 384, 367])
        self.assertEqual(color.get_outputs()[0].shape, [1, 2])
        self.assertEqual(
            video._model_watermark(run, D.id), "Audio8 R7-D  ·  20261215-212814"
        )
        self.assertEqual(D.describe()["hashes"]["memory_color"], releases.LEGACY.color)
        self.assertNotEqual(D.placement, releases.LEGACY.placement)
        self.assertNotEqual(D.color, releases.LEGACY.color)
        self.assertEqual(D.policy, releases.CALIBRATED.policy)

    @unittest.skipUnless(
        PACK_PATH.is_file(), "Set AUDIO8_R7_DIR to use the external data pack"
    )
    def test_real_pack_song_and_restart(self):
        shutil.copyfile(PACK_PATH, self.path / pack.PACK)
        self.assertIn(D.id, [r["id"] for r in self.service.catalog()["versions"]])
        self.assertEqual(self.service.switch(D.id, "audio8-r2")["active"], D.id)
        self.assertEqual(generator.ChartGenerator(self.path).audio_release, D)
        path = self.path / "pulse.wav"
        t = np.arange(22050 * 24) / 22050
        pcm = 0.5 * np.sin(2 * np.pi * 180 * t) * np.exp(
            -32 * (t % (1 / 6))
        ) + 0.2 * np.sin(2 * np.pi * 440 * t) * np.exp(-3 * (t % (1 / 3)))
        with wave.open(str(path), "wb") as out:
            out.setnchannels(1)
            out.setsampwidth(2)
            out.setframerate(22050)
            out.writeframes((32767 * pcm).astype("<i2").tobytes())
        options = first8.GenerationOptions(
            "mid", "balanced", 16, 8.5, 17, expected_version=D.id
        )
        for beats in (32, 64):
            result = self.service.generate(replace(request(path), beats=beats), options)
            self.assertEqual(result["model_version"], D.id)
            self.assertEqual(len(result["bars"]), beats // 4)
            self.assertIn("#END", result["tja"])
            self.assertGreater(result["hits"], 0)
            self.assertEqual("calibration" in result, beats > 32)
        self.assertEqual(self.service.switch("audio8-r6", D.id)["active"], "audio8-r6")


@unittest.skipUnless(find_spec("scipy"), "Optional R7 dependency")
class R7TimelineTests(unittest.TestCase):
    def setUp(self):
        self.frontend = import_module(f"{ROOT.name}.r7_features")
        self.chart = request(ROOT / "pulse.wav")
        self.feat = {
            "onset": np.zeros((2000, 28), "f"),
            "pitch": np.zeros((2000, 21), "f"),
            "structure": np.eye(10, dtype="f")[np.repeat([8, 9], 1000)],
            "boundary": np.zeros(2000, "f"),
            "samples": 20 * 44100,
        }
        self.feat["boundary"][1000] = 1

    def test_clip_position_bpm_change_and_padding(self):
        chart = replace(
            self.chart, song_start=10, offset=0.5, beat_bpms=(120,) * 4 + (180,) * 28
        )
        x = self.frontend.side_inputs(self.feat, chart, lambda: self.fail("no repeats"))
        self.assertEqual(x.shape, (384, 112))
        self.assertAlmostEqual(x[0, 82], 9.5 / 20)
        self.assertAlmostEqual(x[48, 82], 11.5 / 20)
        self.assertAlmostEqual(x[60, 82], (11.5 + 1 / 3) / 20)
        self.assertEqual(x[0, 61 + 8], 1)
        self.assertEqual(x[12, 61 + 9], 1)
        self.assertEqual(x[12, 86 + 1], 1)
        self.assertEqual(x[12, 91 + 1], 1)
        self.assertFalse(np.any(x[-1]))
        with self.assertRaises(audio8.AudioAnalysisError):
            self.frontend.side_inputs(self.feat, replace(chart, offset=1e30), None)

    def test_repeated_phrases_use_only_earlier_predictions(self):
        feat = self.feat
        feat["samples"] = 16 * 44100
        # Four unique 2 s bars repeat once.
        seq = np.random.default_rng(7).normal(size=(800, 28)).astype("f")
        feat["onset"][:1600] = np.tile(seq, (2, 1))
        prev = np.zeros((384, 4), "f")
        prev[0] = (1, 0, 1, 0)
        prev[192] = (1, 1, 0, 0)
        x = self.frontend.side_inputs(feat, replace(self.chart, bpm=120), lambda: prev)
        self.assertFalse(x[:192, 104:].any())
        self.assertEqual(x[192, 104], 1)
        np.testing.assert_array_equal(x[192, -4:], prev[0])
