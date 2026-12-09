import math
import subprocess
import tempfile
import unittest
import wave
from dataclasses import replace
from importlib import import_module
from pathlib import Path
from shutil import which
from struct import iter_unpack, pack
from unittest.mock import patch

from test_chart import SCHEMA, defaults
from test_first8 import ROOT, chart_module

video = import_module(f"{ROOT.name}.video")
BARS = ["1020"] * 8


class PreviewTests(unittest.TestCase):
    def setUp(self):
        settings = defaults(SCHEMA)
        settings["chart"]["bpm"] = 240
        self.chart = chart_module.ChartRequest.from_config(settings, ROOT, [])

    def test_missing_encoder_has_an_actionable_error(self):
        with (
            patch.object(video, "which", return_value=None),
            self.assertRaisesRegex(video.VideoRenderError, "找不到 FFmpeg"),
        ):
            video.render_mp4(self.chart, BARS)

    @unittest.skipUnless(which("ffmpeg"), "FFmpeg is required for MP4 encoding")
    def test_parameter_mode_exports_h264_without_audio(self):
        clip = video.render_mp4(self.chart, BARS)
        self.assertEqual(clip[4:8], b"ftyp")
        self.assertIn(b"avc1", clip)
        self.assertNotIn(b"mp4a", clip)

    @unittest.skipUnless(which("ffmpeg"), "FFmpeg is required for MP4 encoding")
    def test_audio_uses_the_chart_offset(self):
        rate = 8000
        with tempfile.TemporaryDirectory() as directory:
            audio = Path(directory) / "参考 音频.wav"
            with wave.open(str(audio), "wb") as sample:
                sample.setparams((1, 2, rate, 0, "NONE", "not compressed"))
                sample.writeframes(
                    b"".join(
                        pack(
                            "<h", round(16000 * math.sin(2 * math.pi * 440 * i / rate))
                        )
                        for i in range(rate)
                    )
                )
            chart = replace(
                self.chart, offset=-0.5, audio_path=audio, audio_name=audio.name
            )
            clip = Path(directory) / "preview.mp4"
            clip.write_bytes(video.render_mp4(chart, BARS))
            decoded = subprocess.run(
                [
                    which("ffmpeg"),
                    "-v",
                    "error",
                    "-i",
                    str(clip),
                    "-map",
                    "0:a:0",
                    "-ac",
                    "1",
                    "-ar",
                    str(rate),
                    "-f",
                    "s16le",
                    "pipe:1",
                ],
                capture_output=True,
                check=True,
                timeout=10,
            ).stdout
            onset = next(
                i
                for i, (sample,) in enumerate(iter_unpack("<h", decoded))
                if abs(sample) > 1000
            )
            self.assertAlmostEqual(
                onset / rate, video.LEAD_IN + chart.offset, delta=0.06
            )
