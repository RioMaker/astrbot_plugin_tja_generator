import asyncio
import copy
import tempfile
import unittest
from importlib import import_module
from pathlib import Path
from unittest.mock import AsyncMock, patch

from test_chart import SCHEMA, defaults
from test_chat_command import (
    _FakeConfig,
    _FakeContext,
    _install_astrbot_stubs,
    _restore_astrbot_stubs,
)
from test_first8 import ROOT


class PageDefaultTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.data_dir = Path(temp.name)
        saved = _install_astrbot_stubs(self.data_dir)
        self.addCleanup(_restore_astrbot_stubs, saved)
        self.main = import_module(f"{ROOT.name}.main")
        self.config = _FakeConfig(defaults(SCHEMA), SCHEMA)
        self.context = _FakeContext()
        self.plugin = self.main.TjaGenerator(self.context, self.config)
        self.initial = copy.deepcopy(dict(self.config))
        writer = patch.object(self.config, "save_config")
        self.write = writer.start()
        self.addCleanup(writer.stop)

    async def post(self, handler, payload):
        with (
            patch.object(self.main.request, "method", "POST"),
            patch.object(
                self.main.request, "json", AsyncMock(return_value=payload), create=True
            ),
        ):
            return await handler()

    async def read(self):
        return (await self.plugin.settings())["settings"]

    async def test_sectional_audio_length_is_per_request_and_r5_only(self):
        from test_r4 import changing_rhythm

        pcm, _ = changing_rhythm([150] * 56)
        reference = "files/audio_files/track.wav"
        path = self.data_dir / reference
        path.parent.mkdir(parents=True)
        path.write_bytes(b"sample")
        settings = {
            "input_mode": "audio",
            "audio_files": [reference],
            "chart": {"bpm": 150, "beats": 32, "offset": -0.2},
            "model": {"subdivision": "16", "seed": 17},
        }
        payload = {"settings": settings, "fit_audio": True, "render_video": False}
        self.assertEqual(
            (await self.post(self.plugin.generate, payload))["status"], 400
        )
        self.plugin.model.switch("audio8-r5", "audio8-r2")
        with patch.object(self.main, "decode_mono_pcm", return_value=(pcm, False)):
            for clock in ("manual", "auto"):
                settings["model"]["audio_timing"] = clock
                with patch.object(
                    self.main, "render_mp4", return_value=b"video"
                ) as render:
                    result = await self.post(
                        self.plugin.generate, dict(payload, render_video=True)
                    )
                self.assertGreater(result["beats"], 48)
                self.assertTrue(result["sections"])
                chart = render.call_args.args[0]
                self.assertEqual(len(chart.bar_pressures), chart.measures)
                for section in result["sections"]:
                    self.assertEqual(
                        chart.bar_pressures[section["last"] - 1], section["pressure"]
                    )
            settings["chart"]["beats"] = 44
            payload["fit_audio"] = False
            report = await self.post(self.plugin.check, payload)
            self.assertFalse(report["generation_error"])
            self.assertEqual(
                (await self.post(self.plugin.generate, payload))["beats"], 44
            )
            settings["chart"]["beats"] = 721
            self.assertEqual(
                (await self.post(self.plugin.generate, payload))["status"], 400
            )
        self.assertEqual(self.config, self.initial)
        self.write.assert_not_called()

    async def test_specialist_is_separate_from_releases_and_page_defaults(self):
        catalog = await self.plugin.models()
        models = {m["code"]: m for m in catalog["specialists"]}
        self.assertEqual(set(models), {"滚奏", "超车", "里魔宵月"})
        self.assertTrue(models["里魔宵月"]["standalone"])
        for name, version in (("滚奏", "S1"), ("超车", "C1")):
            self.assertEqual(models[name]["name"], name)
            self.assertEqual(models[name]["version"], version)
        self.assertNotIn("S1", {m["id"] for m in catalog["versions"]})
        settings = {
            "model": {"seed": 17, "subdivision": "16"},
            "chart": {"bpm": 180, "difficulty_constant": 9.5, "beats": 32},
        }
        payload = {"settings": settings, "render_video": False}
        generate = self.plugin.generate
        main = await self.post(generate, payload)
        special = await self.post(generate, dict(payload, specialist="里魔宵月"))
        self.assertEqual(special["model_name"], "里魔宵月")
        self.assertEqual(special["model_version"], "M1")
        self.assertNotIn("base_model", special)
        self.assertEqual(sum(special["meter_units"]), 32 * 4)
        self.assertIn("#MEASURE", special["tja"])
        other = await self.post(generate, dict(payload, specialist="滚奏"))
        self.assertEqual(other["base_model"], main["model"])
        self.assertEqual(other["model_version"], "S1")
        self.assertEqual(other["model_name"], "滚奏")
        self.assertEqual(other["model"], models["滚奏"]["run"])
        for alias in ("S1", "swift32", "雨燕"):
            self.assertEqual(
                other, await self.post(generate, dict(payload, specialist=alias))
            )
        self.assertGreater(other["added_32"], 0)
        self.assertEqual(other["hits"], main["hits"] + other["added_32"])
        fast = await self.post(generate, dict(payload, specialist="超车"))
        self.assertEqual(
            fast, await self.post(generate, dict(payload, specialist="C1"))
        )
        self.assertEqual(fast["model_name"], "超车")
        self.assertEqual(fast["model"], models["超车"]["run"])
        self.assertEqual(fast["model_version"], "C1")
        self.assertEqual(fast["base_model"], main["model"])
        self.assertEqual(fast["hits"], main["hits"])
        self.assertIn("#SCROLL", fast["tja"])
        self.assertTrue(fast["overtake_hits"])
        self.assertNotIn("hit_scrolls", fast)
        with patch.object(self.main, "render_mp4", return_value=b"mp4") as render:
            await self.post(
                generate, dict(payload, specialist="超车", render_video=True)
            )
            chart, bars = render.call_args.args
            self.assertEqual(chart.render_tja(bars), fast["tja"])
        self.assertEqual(main, await self.post(generate, payload))
        for value in ("audio8-r3", "", [], None):
            bad = await self.post(generate, dict(payload, specialist=value))
            self.assertEqual(bad["status"], 400)
        self.assertEqual(
            (await self.save({"specialist": "滚奏"}, await self.read()))["status"],
            400,
        )
        self.assertEqual(self.config, self.initial)
        self.write.assert_not_called()

    async def save(self, changes, expected):
        return await self.post(
            self.plugin.settings, {"settings": changes, "expected": expected}
        )

    async def test_save_is_explicit_and_updates_subsequent_requests(self):
        before = await self.read()
        edits = {
            "chart": {"title": "新曲", "bpm": 180.25, "beats": 7, "level": 8},
            "model": {"pressure": "high", "seed": 17},
            "sampling": {"top_k": 4, "temperature": 0.66},
            "render_video": True,
        }
        report = await self.post(self.plugin.check, {"settings": edits})
        self.assertIn("TITLE:新曲", report["tja"])
        self.assertEqual(self.config, self.initial)
        self.write.assert_not_called()
        response = await self.save(edits, before)
        self.write.assert_called_once()
        self.assertEqual(response["settings"], await self.read())
        self.assertNotIn("measures", response["settings"]["chart"])
        for group in ("chart", "model", "sampling"):
            self.assertEqual(self.config[group], self.initial[group] | edits[group])
        self.assertEqual((await self.plugin.check())["tja"], report["tja"])
        spec = self.main.parse_tja_command("170", has_audio=False)
        chart, options = self.plugin._build_chat_request(spec, None)
        self.assertEqual((chart.beats, chart.bpm, chart.title), (7, 170, "新曲"))
        self.assertEqual((options.pressure, options.top_k), ("high", 4))

    async def test_rejects_invalid_or_hidden_values_before_writing(self):
        before = await self.read()
        for changes in (
            [],
            {"extra": "bad"},
            {"chart": {"measures": 2}},
            {"chart": {"beats": -1}},
            {"chart": {"difficulty_constant": -1}},
            {"chart": {"title": "恶意\n#END"}},
            {"model": {"source_constant": 2.5}},
            {"model": {"audio_style": "invalid"}},
            {"model": {"audio_timing": "invalid"}},
            {"model": {"audio_big": "invalid"}},
            {"sampling": {"audio_temperature": 5}},
            {"sampling": {"top_p": 0}},
            {"input_mode": "audio"},
            {"audio_files": ["files/audio_files/../outside.wav"]},
            {"don_sound": None},
            {"ka_sound": ["files/ka_sound/missing.ogg"]},
            {"render_video": 1},
        ):
            with self.subTest(changes=changes):
                self.assertEqual((await self.save(changes, before))["status"], 400)
                self.assertEqual(self.config, self.initial)
        self.write.assert_not_called()

    async def test_template_only_settings_still_work_without_changing_defaults(self):
        before = await self.read()
        edits = {"chart": {"beats": 1024, "course": "Normal"}}
        report = await self.post(self.plugin.check, {"settings": edits})
        self.assertTrue(report["valid"])
        self.assertIn("COURSE:Normal", report["tja"])
        self.assertEqual((await self.save(edits, before))["status"], 400)
        self.write.assert_not_called()

    async def test_audio_and_custom_sounds_must_be_real_plugin_files(self):
        edits = {"input_mode": "audio", "model": {"audio_style": "stamina"}}
        for field in ("audio_files", "don_sound", "ka_sound"):
            reference = f"files/{field}/测试.ogg"
            path = self.data_dir / reference
            path.parent.mkdir(parents=True)
            path.write_bytes(b"sample")
            edits[field] = [reference]
        saved = (await self.save(edits, await self.read()))["settings"]
        self.assertEqual(saved["audio_files"], edits["audio_files"])
        self.assertEqual(saved["model"]["style"], self.initial["model"]["style"])
        updated = (await self.save({"input_mode": "parameters"}, saved))["settings"]
        self.assertEqual(updated["audio_files"], edits["audio_files"])
        self.assertEqual(updated["model"]["audio_style"], "stamina")

    async def test_two_editors_cannot_overwrite_each_other(self):
        expected = await self.read()
        requests = [
            {"settings": {"chart": {"bpm": bpm}}, "expected": expected}
            for bpm in (166, 188)
        ]
        with (
            patch.object(self.main.request, "method", "POST"),
            patch.object(
                self.main.request, "json", AsyncMock(side_effect=requests), create=True
            ),
        ):
            first, second = await asyncio.gather(
                self.plugin.settings(), self.plugin.settings()
            )
        self.assertEqual(first["settings"]["chart"]["bpm"], 166)
        self.assertEqual(second["status"], 409)
        self.assertEqual((await self.read())["chart"]["bpm"], 166)
        self.write.assert_called_once()

    async def test_save_error_keeps_previous_defaults_and_allows_retry(self):
        before = await self.read()
        self.write.side_effect = OSError("disk unavailable")
        changes = {"chart": {"level": 10}, "model": {"seed": 42}}
        response = await self.save(changes, before)
        self.assertEqual(response["status"], 503)
        self.assertEqual(self.config, self.initial)
        self.write.side_effect = None
        result = await self.save(changes, before)
        self.assertEqual(result["settings"]["chart"]["level"], 10)

    async def test_settings_methods_registered_and_removed(self):
        registered = [
            methods
            for path, _, methods, _ in self.context.registered_web_apis
            if path.endswith("/settings")
        ]
        self.assertEqual(registered, [["GET", "POST"]])
        await self.plugin.terminate()
        self.assertEqual(self.context.registered_web_apis, [])
