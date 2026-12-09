import math
import subprocess
import tempfile
import unittest
import wave
from dataclasses import replace
from importlib import import_module
from io import BytesIO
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

    def test_white_preview_draws_the_course_icon_and_actual_level(self):
        from PIL import Image, ImageChops

        def first_frame(course, level):
            chart = replace(self.chart, course=course, level=level)
            with BytesIO() as stream:
                video._write_frames(stream, chart, BARS, 1)
                stream.seek(0)
                with Image.open(stream) as rendered:
                    return rendered.convert("RGB")

        oni = first_frame("Oni", 7)
        edit = first_frame("Edit", 7)
        red, _, blue = oni.getpixel((57, 264))
        self.assertGreater(red - blue, 50)
        red, _, blue = edit.getpixel((57, 264))
        self.assertGreater(blue - red, 50)

        star_red, star_green, star_blue = oni.getpixel((123, 247))
        self.assertGreater(star_green - star_blue, 50)
        self.assertGreater(star_red, star_green)
        level_text = (140, 233, 215, 268)
        level_ten = first_frame("Oni", 10)
        self.assertIsNotNone(
            ImageChops.difference(
                oni.crop(level_text), level_ten.crop(level_text)
            ).getbbox()
        )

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
