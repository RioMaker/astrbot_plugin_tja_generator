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

    def test_hit_track_places_don_and_ka_in_a_partial_final_measure(self):
        import numpy as np

        rate = video.SAMPLE_RATE
        chart = replace(self.chart, beats=7, offset=17.0)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "hits.wav"
            video._write_hit_track(path, chart, ["1020", "304"], 4.0)
            with wave.open(str(path), "rb") as recording:
                self.assertEqual(recording.getframerate(), rate)
                pcm = np.frombuffer(
                    recording.readframes(recording.getnframes()), dtype="<i2"
                ).astype(np.float64)

        self.assertFalse(pcm[: round(video.LEAD_IN * rate)].any())
        peaks = []
        for name, delay in (("don", 0), ("ka", 0.5), ("don", 1), ("ka", 1.5)):
            with wave.open(str(video.HIT_SOUNDS / f"{name}.wav"), "rb") as effect:
                reference = np.frombuffer(
                    effect.readframes(effect.getnframes()), dtype="<i2"
                ).astype(np.float64)
            start = round((video.LEAD_IN + delay) * rate)
            played = pcm[start : start + len(reference)]
            similarity = np.dot(reference, played) / (
                np.linalg.norm(reference) * np.linalg.norm(played)
            )
            self.assertGreater(similarity, 0.999)
            peaks.append(np.abs(played).max())
        self.assertGreater(peaks[2], peaks[0])
        self.assertGreater(peaks[3], peaks[1])

    @unittest.skipUnless(which("ffmpeg"), "FFmpeg is required for MP4 encoding")
    def test_parameter_mode_exports_h264_with_audio(self):
        clip = video.render_mp4(self.chart, BARS)
        self.assertEqual(clip[4:8], b"ftyp")
        self.assertIn(b"avc1", clip)
        self.assertIn(b"mp4a", clip)

    @unittest.skipUnless(which("ffmpeg"), "FFmpeg is required for MP4 encoding")
    def test_reference_audio_uses_offset_and_drums_continue_after_it_ends(self):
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
            samples = [sample for (sample,) in iter_unpack("<h", decoded)]
            onset = next(i for i, sample in enumerate(samples) if abs(sample) > 1000)
            self.assertAlmostEqual(
                onset / rate, video.LEAD_IN + chart.offset, delta=0.06
            )
            next_bar = round((video.LEAD_IN + 1) * rate)
            self.assertGreater(
                max(abs(sample) for sample in samples[next_bar : next_bar + rate // 8]),
                1000,
            )

    @unittest.skipUnless(which("ffmpeg"), "FFmpeg is required for MP4 encoding")
    def test_custom_don_and_ka_sounds_support_nonstandard_wav_and_ogg(self):
        import numpy as np

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            # 48 kHz stereo custom don WAV (non-standard format -> decoded via FFmpeg)
            custom_don = root / "custom_don.wav"
            don_sr = 48000
            don_t = np.arange(int(don_sr * 0.08)) / don_sr
            don_sig = np.rint(
                18000 * np.sin(2 * math.pi * 160 * don_t) * np.exp(-don_t * 30)
            ).astype("<i2")
            stereo = np.column_stack((don_sig, don_sig)).tobytes()
            with wave.open(str(custom_don), "wb") as sample:
                sample.setparams((2, 2, don_sr, 0, "NONE", "not compressed"))
                sample.writeframes(stereo)

            # Custom ka encoded as OGG Vorbis / Opus via FFmpeg
            raw_ka = root / "raw_ka.wav"
            ka_sr = 44100
            ka_t = np.arange(int(ka_sr * 0.05)) / ka_sr
            ka_sig = np.rint(
                20000 * np.sin(2 * math.pi * 1200 * ka_t) * np.exp(-ka_t * 50)
            ).astype("<i2")
            with wave.open(str(raw_ka), "wb") as sample:
                sample.setparams((1, 2, ka_sr, 0, "NONE", "not compressed"))
                sample.writeframes(ka_sig.tobytes())
            custom_ka = root / "custom_ka.ogg"
            subprocess.run(
                [
                    which("ffmpeg"),
                    "-v",
                    "error",
                    "-y",
                    "-i",
                    str(raw_ka),
                    str(custom_ka),
                ],
                check=True,
                timeout=10,
            )

            chart = replace(
                self.chart,
                beats=8,
                don_sound_path=custom_don,
                ka_sound_path=custom_ka,
            )
            hits_custom = root / "hits_custom.wav"
            hits_default = root / "hits_default.wav"
            video._write_hit_track(hits_custom, chart, ["1020", "3040"], 4.0)
            video._write_hit_track(
                hits_default,
                replace(chart, don_sound_path=None, ka_sound_path=None),
                ["1020", "3040"],
                4.0,
            )
            self.assertNotEqual(hits_custom.read_bytes(), hits_default.read_bytes())

            clip = video.render_mp4(chart, ["1020", "3040"])
            self.assertEqual(clip[4:8], b"ftyp")
            self.assertIn(b"avc1", clip)
            self.assertIn(b"mp4a", clip)
            self.assertNotIn(b"Versilian Community Sample Library", clip)

    def test_dynamic_bottom_hud_hides_title_by_default_and_updates_by_progress(self):
        from PIL import Image, ImageChops

        def render_frame(chart_obj, frame_idx, total_frames=1, fps=60):
            with BytesIO() as stream:
                video._write_frames(
                    stream,
                    chart_obj,
                    ["1020", "2010"],
                    total_frames,
                    raw=False,
                    fps=fps,
                )
                data = stream.getvalue()
            # Split concatenated JPEGs by SOI marker when total_frames > 1
            parts = [b"\xff\xd8" + chunk for chunk in data.split(b"\xff\xd8")[1:]]
            with Image.open(BytesIO(parts[frame_idx])) as rendered:
                return rendered.convert("RGB")

        # 1) Default hides custom title at y=365..410, while show_title=True renders it.
        default_chart = replace(
            self.chart,
            beats=8,
            title="超级炫酷自定义标题",
            show_title=False,
            difficulty_constant=8.0,
            bar_pressures=("low", "high"),
        )
        titled_chart = replace(default_chart, show_title=True)
        img_default = render_frame(default_chart, 0)
        img_titled = render_frame(titled_chart, 0)
        title_band = (180, 360, 780, 400)
        default_diff = ImageChops.difference(
            img_default.crop(title_band),
            Image.new("RGB", (600, 40), "#fdfdfc"),
        )
        titled_diff = ImageChops.difference(
            img_titled.crop(title_band),
            Image.new("RGB", (600, 40), "#fdfdfc"),
        )
        # No title rendered when show_title=False (all pixels remain near white background).
        self.assertLessEqual(
            max(max(extrema) for extrema in default_diff.getextrema()), 4
        )
        # Custom title renders high-contrast text in the title band when show_title=True.
        self.assertGreater(
            max(max(extrema) for extrema in titled_diff.getextrema()), 100
        )

        # 2) Dynamic HUD updates when song progresses from bar 0 ("low") to bar 1 ("high").
        # At 240 BPM, 1 bar = 1.0s; LEAD_IN = 1.5s -> bar 0 at t=1.6s, bar 1 at t=2.6s.
        fps = 10
        total_frames = 30
        frame_bar0 = render_frame(default_chart, 16, total_frames=total_frames, fps=fps)
        frame_bar1 = render_frame(default_chart, 26, total_frames=total_frames, fps=fps)
        hud_band = (80, 395, 880, 475)
        self.assertIsNotNone(
            ImageChops.difference(
                frame_bar0.crop(hud_band), frame_bar1.crop(hud_band)
            ).getbbox()
        )

    @unittest.skipUnless(which("ffmpeg"), "FFmpeg is required for MP4 encoding")
    def test_high_fps_60_and_120_export_valid_mp4(self):
        ffprobe = which("ffprobe")
        for target_fps in (60, 120):
            with self.subTest(fps=target_fps):
                chart = replace(self.chart, beats=8, video_fps=target_fps)
                clip = video.render_mp4(chart, ["1020", "2010"])
                self.assertEqual(clip[4:8], b"ftyp")
                self.assertIn(b"avc1", clip)
                if ffprobe:
                    with tempfile.TemporaryDirectory() as directory:
                        out = Path(directory) / f"fps_{target_fps}.mp4"
                        out.write_bytes(clip)
                        rate = subprocess.run(
                            [
                                ffprobe,
                                "-v",
                                "error",
                                "-select_streams",
                                "v:0",
                                "-show_entries",
                                "stream=r_frame_rate",
                                "-of",
                                "default=noprint_wrappers=1:nokey=1",
                                str(out),
                            ],
                            capture_output=True,
                            text=True,
                            check=True,
                            timeout=10,
                        ).stdout.strip()
                        num, _, den = rate.partition("/")
                        actual_fps = float(num) / float(den or 1)
                        self.assertAlmostEqual(actual_fps, target_fps, delta=0.5)
