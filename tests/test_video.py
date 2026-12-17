import json
import math
import subprocess
import tempfile
import unittest
import wave
from dataclasses import replace
from fractions import Fraction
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
                # Compare only up to the next hit. The ka tail can be longer.
                reference = np.frombuffer(
                    effect.readframes(rate // 2), dtype="<i2"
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
        self.assertNotIn(b"Versilian Community Sample Library", clip)

    @unittest.skipUnless(which("ffmpeg"), "FFmpeg is required for MP4 encoding")
    def test_named_clip_starts_with_selected_music_and_no_preview_padding(self):
        import numpy as np

        rate = 16000
        with tempfile.TemporaryDirectory() as directory:
            audio = Path(directory) / "source.wav"
            # Only the second second contains sound. The chart has no hits.
            samples = np.zeros(3 * rate, dtype="<i2")
            samples[rate : 2 * rate] = 12000 * np.sin(
                880 * math.pi * np.arange(rate) / rate
            )
            with wave.open(str(audio), "wb") as sample:
                sample.setparams((1, 2, rate, 0, "NONE", "not compressed"))
                sample.writeframes(samples.tobytes())
            chart = replace(
                self.chart,
                beats=4,
                audio_path=audio,
                audio_name=audio.name,
                offset=-0.25,
                song_start=1,
                song_duration=1.0,
            )
            path = Path(directory) / "result.mp4"
            path.write_bytes(video.render_mp4(chart, ["0"], for_chat=True))
            decoded = subprocess.run(
                [
                    which("ffmpeg"),
                    "-v",
                    "error",
                    "-i",
                    str(path),
                    "-ac",
                    "1",
                    "-ar",
                    str(rate),
                    "-f",
                    "s16le",
                    "pipe:1",
                ],
                check=True,
                capture_output=True,
                timeout=10,
            )
            signal = np.frombuffer(decoded.stdout, dtype="<i2")
            self.assertAlmostEqual(len(signal) / rate, 1.0, delta=0.05)
            self.assertGreater(np.max(signal[: rate // 10]), 1000)
            self.assertGreater(np.max(signal[-rate // 10 :]), 1000)

    @unittest.skipUnless(which("ffmpeg"), "FFmpeg is required for MP4 encoding")
    def test_named_song_controls_loud_music_but_keeps_quiet_parts_and_timed_hits(self):
        import numpy as np

        rate = video.SAMPLE_RATE
        # Music only on the left lets us measure the centered drums separately.
        tone = np.sin(2 * math.pi * 440 * np.arange(rate) / rate)
        samples = np.zeros((3 * rate, 2), dtype="<i2")
        samples[:, 0] = np.concatenate([tone * amp for amp in (1300, 30000, 1300)])
        with tempfile.TemporaryDirectory() as directory:
            audio = Path(directory) / "song.wav"
            with wave.open(str(audio), "wb") as sample:
                sample.setparams((2, 2, rate, 0, "NONE", "not compressed"))
                sample.writeframes(samples.tobytes())
            chart = replace(
                self.chart,
                beats=12,
                audio_path=audio,
                audio_name=audio.name,
                offset=-0.25,
                song_duration=3.0,
            )
            clip = video.render_mp4(chart, ["0", "1020", "0"], for_chat=True)
        pcm = self._decode_stereo(clip)

        def music_rms(start):
            # The centered drums (including their tails) cancel in L - R.
            segment = pcm[round(start * rate) : round((start + 0.1) * rate)]
            return np.sqrt(np.mean((segment[:, 0] - segment[:, 1]) ** 2))

        # Soft passages keep their original mix level, including after release.
        quiet = 1300 / 32768 * 0.58 / math.sqrt(2)
        for start in (0.5, 2.8):
            self.assertAlmostEqual(music_rms(start), quiet, delta=0.002)
        self.assertGreater(music_rms(1.6), 4 * quiet)
        self.assertLess(music_rms(1.6), 0.105)  # Fixed gain gave ~0.38 RMS.

        # Check gain against the actual samples at the expected beat, so a
        # limiter adding uncompensated lookahead would also fail this check.
        for seconds, name in ((1.25, "don"), (1.75, "ka")):
            sound = video._load_hit_sample(
                video.HIT_SOUNDS / f"{name}.wav", is_custom=False, label=name
            )
            start = round(seconds * rate)
            hit = pcm[start : start + len(sound), 1]
            gain = np.dot(hit, sound) / np.dot(sound, sound)
            self.assertAlmostEqual(gain, 0.28 * 1.65, delta=0.055)

    @unittest.skipUnless(which("ffmpeg"), "FFmpeg is required for MP4 encoding")
    def test_overlapping_roll_is_limited_without_quieting_other_hits(self):
        import numpy as np

        rate = video.SAMPLE_RATE
        with tempfile.TemporaryDirectory() as directory:
            audio = Path(directory) / "silent.wav"
            don = Path(directory) / "long-don.wav"
            # Four 200 Hz tails align at 125 ms intervals and exceed full scale.
            tone = 30000 * np.sin(2 * math.pi * 200 * np.arange(rate // 2) / rate)
            for path, samples in ((audio, np.zeros(rate * 3)), (don, tone)):
                with wave.open(str(path), "wb") as sample:
                    sample.setparams((1, 2, rate, 0, "NONE", "not compressed"))
                    sample.writeframes(samples.astype("<i2").tobytes())
            chart = replace(
                self.chart,
                beats=12,
                audio_path=audio,
                audio_name=audio.name,
                don_sound_path=don,
                offset=-0.125,
                song_duration=3.0,
            )
            clip = video.render_mp4(chart, ["1", "11110000", "1"], for_chat=True)
        pcm = self._decode_stereo(clip)[:, 0]
        for start in (0.25, 2.25):
            hit = pcm[round(start * rate) : round((start + 0.1) * rate)]
            self.assertAlmostEqual(np.sqrt(np.mean(hit**2)), 0.30, delta=0.035)
        peak = np.max(np.abs(pcm[round(1.52 * rate) : round(1.60 * rate)]))
        self.assertGreater(peak, 0.8)
        self.assertLess(peak, 1.0)

    def _decode_stereo(self, clip):
        import numpy as np

        decoded = subprocess.run(
            [
                which("ffmpeg"),
                "-v",
                "error",
                "-i",
                "pipe:0",
                "-map",
                "0:a:0",
                "-f",
                "f32le",
                "pipe:1",
            ],
            input=clip,
            capture_output=True,
            check=True,
            timeout=10,
        )
        return np.frombuffer(decoded.stdout, dtype="<f4").reshape(-1, 2)

    def test_reference_gain_ignores_silence_and_keeps_normal_recordings(self):
        import numpy as np

        rate = 16000
        tone = np.sin(2 * np.pi * 440 * np.arange(rate) / rate)
        for samples in (tone * 0.5, tone * 0.0001, np.zeros(rate)):
            self.assertEqual(video.reference_audio_gain(samples, rate), 1.0)
        quiet = tone * 0.02
        padded = np.pad(quiet, (rate * 6, rate))
        padded[0] = 0.9  # A single click must not set the level of the recording.
        gain = video.reference_audio_gain(quiet, rate)
        self.assertGreater(gain, 6)
        self.assertAlmostEqual(video.reference_audio_gain(padded, rate), gain)
        self.assertLessEqual(video.reference_audio_gain(tone * 0.002, rate), 32)

    @unittest.skipUnless(which("ffmpeg"), "FFmpeg is required for MP4 encoding")
    def test_quiet_reference_lifts_only_music_and_keeps_hit_timing(self):
        import numpy as np

        rate = video.SAMPLE_RATE
        # Music on one side lets us isolate the centered drums after AAC encoding.
        tone = np.sin(2 * np.pi * 440 * np.arange(2 * rate) / rate)
        samples = np.zeros((2 * rate, 2), dtype="<i2")
        samples[:, 0] = np.rint(320 * tone)
        samples[rate // 2 : rate // 2 + 200, 0] = 30000
        with tempfile.TemporaryDirectory() as directory:
            audio = Path(directory) / "quiet.wav"
            with wave.open(str(audio), "wb") as sample:
                sample.setparams((2, 2, rate, 0, "NONE", "not compressed"))
                sample.writeframes(samples.tobytes())
            mono = samples.mean(axis=1) / 32768
            chart = replace(
                self.chart,
                beats=8,
                audio_path=audio,
                audio_name=audio.name,
                offset=-0.25,
                reference_gain=video.reference_audio_gain(mono, rate),
            )
            clip = video.render_mp4(chart, ["1020", "12121212"], for_chat=True)
        pcm = self._decode_stereo(clip)
        music = pcm[:, 0] - pcm[:, 1]
        onset = np.flatnonzero(np.abs(music) > 0.04)[0]
        self.assertAlmostEqual(onset / rate, 1.25, delta=0.01)
        self.assertLess(np.abs(pcm).max(), 1.0)
        during_roll = music[round(2.55 * rate) : round(3.2 * rate)]
        self.assertGreater(np.sqrt(np.mean(during_roll**2)), 0.06)
        for seconds, name in ((1.5, "don"), (2.0, "ka")):
            sound = video._load_hit_sample(
                video.HIT_SOUNDS / f"{name}.wav", is_custom=False, label=name
            )
            start = round(seconds * rate)
            hit = pcm[start : start + len(sound), 1]
            self.assertAlmostEqual(
                np.dot(hit, sound) / np.dot(sound, sound), 0.28, delta=0.035
            )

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

    def _still(self, chart):
        from PIL import Image

        with BytesIO() as stream:
            video._write_frames(stream, chart, BARS, 1, raw=True)
            return Image.frombytes(
                "RGB", (video.WIDTH, video.HEIGHT), stream.getvalue()
            )

    def test_model_run_only_changes_the_top_right_watermark(self):
        from PIL import ImageChops

        bare = self._still(self.chart)
        for run, label in (
            ("20261212-152124-audio8", "Audio8  ·  20261212-152124"),
            ("20261209-111400-first8", "First8  ·  20261209-111400"),
        ):
            with self.subTest(run=run):
                self.assertEqual(video._model_watermark(run), label)
                marked = self._still(replace(self.chart, model_run=run))
                left, top, right, bottom = ImageChops.difference(marked, bare).getbbox()
                self.assertGreater(left, 680)
                self.assertGreater(top, 10)
                self.assertLessEqual(right, video.WIDTH - 20)
                self.assertLess(bottom, 50)
        self.assertEqual(video._model_watermark("custom-run"), "custom-run")
        self.assertEqual(
            video._model_watermark("20261212-152124-audio8", "audio8-r3"),
            "Audio8 R3  ·  20261212-152124",
        )
        self.assertEqual(
            video._model_watermark("20261212-152124-audio8", "audio8-r4-gru"),
            "Audio8 R4 GRU  ·  20261212-152124",
        )

    def test_hud_has_fixed_columns_and_moves_below_a_custom_title(self):
        from PIL import Image, ImageChops

        chart = replace(self.chart, title="自定义标题", difficulty_constant=None)
        plain = self._still(chart)
        titled = self._still(replace(chart, show_title=True))
        rated = self._still(replace(chart, difficulty_constant=8.5))
        white = Image.new("RGB", plain.size, "#fdfdfc")
        title_band = (180, 350, 780, 400)
        self.assertIsNone(
            ImageChops.difference(plain, white).crop(title_band).getbbox()
        )
        self.assertIsNotNone(
            ImageChops.difference(titled, white).crop(title_band).getbbox()
        )
        hud = (220, 400, 740, 470)
        self.assertEqual(plain.crop(hud), titled.crop((220, 445, 740, 515)))
        for x in (324, 480, 636):
            column = (x - 65, 429, x + 65, 470)
            self.assertIsNotNone(
                ImageChops.difference(plain, white).crop(column).getbbox()
            )
        changed = ImageChops.difference(plain, rated).getbbox()
        self.assertGreater(changed[0], 402)
        self.assertLess(changed[2], 558)

    def test_changed_values_fade_for_150_ms_independent_of_frame_rate(self):
        from PIL import Image

        chart = replace(
            self.chart,
            beats=12,
            bar_bpms=(240.0, 190.0, 190.0),
            bar_pressures=("low", "high", "high"),
            difficulty_constant=8.5,
        )
        hud = (220, 400, 740, 470)
        old = self._still(chart).crop(hud)
        new = self._still(
            replace(chart, bar_bpms=(190.0,), bar_pressures=("high",))
        ).crop(hud)
        self.assertNotEqual(old, new)
        size = (video.WIDTH, video.HEIGHT)
        for fps in (60, 90, 120):
            with self.subTest(fps=fps), BytesIO() as stream:
                # At 240 BPM each bar lasts one second. Start at the first change.
                end = math.ceil(0.15 * fps)
                with patch.object(video, "LEAD_IN", -1.0):
                    video._write_frames(
                        stream, chart, ["0"] * 3, end + 2, raw=True, fps=fps
                    )
                stream.seek(0)
                for frame in range(end + 2):
                    rgb = stream.read(video.WIDTH * video.HEIGHT * 3)
                    actual = Image.frombytes("RGB", size, rgb).crop(hud)
                    progress = min(1.0, frame / (0.15 * fps))
                    self.assertEqual(actual, Image.blend(old, new, progress))

        # The next bar has identical values. It must not replay the transition.
        with patch.object(video, "LEAD_IN", -(1 + 240 / 190 + 0.05)):
            self.assertEqual(self._still(chart).crop(hud), new)

    @unittest.skipUnless(which("ffmpeg"), "FFmpeg is required for MP4 encoding")
    def test_chat_note_scrolls_through_keyframe_and_hud_change(self):
        import numpy as np

        chart = replace(
            self.chart, beats=8, bpm=180, video_fps=60, bar_pressures=("low", "high")
        )
        clip = video.render_mp4(chart, ["0", "01000000"], for_chat=True)
        # Decode a strip through the red note, preserving any skipped frames.
        strip = subprocess.run(
            [
                which("ffmpeg"),
                "-v",
                "error",
                "-i",
                "pipe:0",
                "-an",
                "-vf",
                "crop=640:4:320:264",
                "-vsync",
                "0",
                "-pix_fmt",
                "rgb24",
                "-f",
                "rawvideo",
                "pipe:1",
            ],
            input=clip,
            capture_output=True,
            check=True,
            timeout=10,
        ).stdout
        rgb = np.frombuffer(strip, dtype=np.uint8).reshape(-1, 4, 640, 3).mean(axis=1)
        # The note hits at 3 s. Follow it across the keyframe at 2 s and the
        # start of the second bar at 2.833 s while it is fully inside the crop.
        visible = rgb[112:174]
        red = visible[:, :, 0] - visible[:, :, 2] > 70
        self.assertTrue(red.any(axis=1).all())
        centers = (red @ np.arange(640)) / red.sum(axis=1)
        expected_step = video.PIXELS_PER_BAR * chart.bpm / (240 * chart.video_fps)
        np.testing.assert_allclose(-np.diff(centers), expected_step, atol=2.0)

    @unittest.skipUnless(
        which("ffmpeg") and which("ffprobe"), "FFmpeg and FFprobe required"
    )
    def test_chat_stream_has_even_timestamps_without_frame_reordering(self):
        for fps in (60, 90, 120):
            with self.subTest(fps=fps):
                chart = replace(self.chart, beats=8, video_fps=fps)
                clip = video.render_mp4(chart, ["1212" * 4, "2121" * 4], for_chat=True)
                info = json.loads(
                    subprocess.run(
                        [
                            which("ffprobe"),
                            "-v",
                            "error",
                            "-select_streams",
                            "v:0",
                            "-show_entries",
                            "stream=profile,time_base:packet=pts,dts,flags",
                            "-of",
                            "json",
                            "pipe:0",
                        ],
                        input=clip,
                        capture_output=True,
                        check=True,
                        timeout=10,
                    ).stdout
                )
                stream = info["streams"][0]
                self.assertIn("Baseline", stream["profile"])
                packets = info["packets"]
                # Two one-second bars plus the lead-in and tail.
                self.assertEqual(len(packets), 4 * fps)
                tick = Fraction(stream["time_base"])
                for index, packet in enumerate(packets):
                    self.assertEqual(packet["pts"], packet["dts"])
                    self.assertEqual(packet["pts"] * tick, Fraction(index, fps))
                    self.assertEqual("K" in packet["flags"], index % (2 * fps) == 0)

    @unittest.skipUnless(which("ffmpeg"), "FFmpeg is required for MP4 encoding")
    def test_supported_frame_rates_export_valid_mp4(self):
        ffprobe = which("ffprobe")
        for target_fps in (60, 90, 120):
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
