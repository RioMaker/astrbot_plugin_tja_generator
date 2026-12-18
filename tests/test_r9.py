import tempfile
import unittest
from dataclasses import replace
from importlib import import_module
from pathlib import Path

from test_audio8 import audio8, generator
from test_audio_analysis import _render_pulse_track
from test_chart import SCHEMA, defaults
from test_first8 import ROOT, chart_module

releases = import_module(f"{ROOT.name}.releases")
audio8m = import_module(f"{ROOT.name}.audio8m")
first8 = import_module(f"{ROOT.name}.first8")
tja_import = import_module(f"{ROOT.name}.tja_import")


def _pulse_pcm(bpm: float, seconds: float):
    step = 60.0 / bpm
    events = [
        (i * step, 1.0 if i % 4 == 0 else 0.7, 220.0, 0.05)
        for i in range(int(seconds / step))
    ]
    return _render_pulse_track(sr=22050, duration=seconds, events=events)


class Audio8MR9Tests(unittest.TestCase):
    def test_verify_and_generate_short_and_long_charts(self):
        model = audio8.AudioEightModel(releases.JOINT_MASKED)
        model.check_optional_files()
        model.verify()

        pcm = _pulse_pcm(160.0, 20.0)
        cfg = defaults(SCHEMA)
        cfg["chart"].update(bpm=160.0, beats=32, difficulty_constant=8.5, offset=0.0)
        cfg["model"].update(seed=17, subdivision="16", audio_big="natural")
        chart = replace(
            chart_module.ChartRequest.from_config(cfg, ROOT, []),
            mode="audio",
            audio_name="pulse160.wav",
            audio_path=ROOT / "pulse160.wav",
        )
        options = replace(
            first8.GenerationOptions.from_config(cfg, chart, allow_extended=True),
            audio_pcm=pcm,
        )
        res = model.generate(chart, options)
        self.assertEqual(res["model_version"], "audio8-r9")
        self.assertEqual(res["model"], releases.JOINT_MASKED.run)
        self.assertGreater(res["hits"], 0)
        chosen, _headers, lines = tja_import._course(res["tja"], "Oni")
        self.assertEqual(chosen, "Oni")
        self.assertEqual(len(res["bars"]), 8)
        self.assertEqual(len(list(tja_import._measures(lines))), 8)

        # Big-note off must produce zero big notes (3 or 4).
        res_nobig = model.generate(chart, replace(options, big_style="off"))
        self.assertFalse(
            any(ch in ("3", "4") for bar in res_nobig["bars"] for ch in bar)
        )

        # Extended > 8 bars also succeeds without failing.
        chart_long = replace(chart, beats=48)
        res_long = model.generate(
            chart_long,
            replace(options, allow_extended=True, auto_sections=True),
        )
        self.assertEqual(res_long["model_version"], "audio8-r9")
        self.assertEqual(len(res_long["bars"]), 12)
        self.assertGreater(res_long["hits"], res["hits"] * 0.5)

    def test_generator_supports_per_request_version_override_without_changing_default(
        self,
    ):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            service = generator.ChartGenerator(root)
            self.assertEqual(service.catalog()["active"], "audio8-r2")

            pcm = _pulse_pcm(170.0, 14.0)
            cfg = defaults(SCHEMA)
            cfg["chart"].update(
                bpm=170.0, beats=32, difficulty_constant=8.0, offset=0.0
            )
            cfg["model"].update(seed=23, subdivision="16")
            chart = replace(
                chart_module.ChartRequest.from_config(cfg, root, []),
                mode="audio",
                audio_name="pulse170.wav",
                audio_path=root / "pulse170.wav",
            )

            opt_r9 = replace(
                first8.GenerationOptions.from_config(cfg, chart, allow_extended=True),
                audio_pcm=pcm,
                audio_version="audio8-r9",
                require_audio_controls=True,
            )
            out_r9 = service.generate(chart, opt_r9)
            self.assertEqual(out_r9["model_version"], "audio8-r9")
            self.assertGreater(out_r9["hits"], 0)
            self.assertEqual(service.catalog()["active"], "audio8-r2")
            self.assertFalse((root / "audio8-selection.json").exists())

            opt_r1 = replace(
                first8.GenerationOptions.from_config(cfg, chart),
                audio_pcm=pcm,
                audio_version="audio8-r1",
                require_audio_controls=False,
            )
            out_r1 = service.generate(chart, opt_r1)
            self.assertEqual(out_r1["model_version"], "audio8-r1")
            self.assertEqual(service.catalog()["active"], "audio8-r2")

            # R1 still rejects require_audio_controls even when selected explicitly.
            with self.assertRaises(first8.ChartConfigError):
                service.generate(chart, replace(opt_r1, require_audio_controls=True))

    def test_resolve_aliases(self):
        self.assertEqual(releases.resolve_audio_release("R9"), releases.JOINT_MASKED)
        self.assertEqual(releases.resolve_audio_release("r9"), releases.JOINT_MASKED)
        self.assertEqual(
            releases.resolve_audio_release("Audio8M"), releases.JOINT_MASKED
        )
        self.assertEqual(releases.resolve_audio_release("r1"), releases.LEGACY)
        self.assertEqual(
            releases.resolve_audio_release("R4-GRU"), releases.ADAPTIVE_GRU
        )
        self.assertEqual(releases.resolve_audio_release("r7d"), releases.R7D)
        self.assertIsNone(releases.resolve_audio_release("R99"))
