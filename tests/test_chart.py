import copy
import json
import tempfile
import unittest
from pathlib import Path

from chart import ChartRequest, migrate_generation_settings

SCHEMA = json.loads(
    (Path(__file__).resolve().parents[1] / "_conf_schema.json").read_text("utf-8")
)


def defaults(schema):
    return {
        key: defaults(item["items"])
        if item["type"] == "object"
        else copy.deepcopy(item["default"])
        for key, item in schema.items()
    }


class ChartConfigTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.config = defaults(SCHEMA)

    def request(self):
        return ChartRequest.from_config(
            self.config, self.root, SCHEMA["audio_files"]["file_types"]
        )

    def test_parameters_ignore_stale_audio_and_only_emit_empty_measures(self):
        self.config.update(
            audio_files=["files/audio_files/已移除.wav"], render_video=True
        )
        self.config["requirements"] = "结尾增加连打\n#START"
        self.config["chart"].update(
            title="夏祭　练习", bpm=150.5, level=7, beats=32, offset=-0.125
        )
        chart = self.request()
        self.assertEqual(chart.requirements, self.config["requirements"])
        self.assertTrue(chart.render_video)
        self.assertEqual(
            chart.blank_tja(),
            "TITLE:夏祭　练习\nBPM:150.5\nWAVE:\nOFFSET:-0.125\n\nCOURSE:Oni\nLEVEL:7\n\n"
            "#START\n" + "0,\n" * 8 + "#END\n",
        )

    def test_partial_measure_preserves_requested_beat_count(self):
        self.config["chart"]["beats"] = 7
        chart = self.request()
        self.assertEqual(chart.measures, 2)
        self.assertTrue(
            chart.blank_tja().endswith("#START\n0,\n#MEASURE 3/4\n0,\n#END\n")
        )

    def test_upgrade_preserves_legacy_length_and_difficulty(self):
        settings = self.config["chart"]
        settings["measures"] = 6
        self.config["model"]["source_constant"] = 9.1
        self.assertEqual(self.request().beats, 24)
        self.assertTrue(migrate_generation_settings(self.config))
        self.assertEqual(settings["beats"], 24)
        self.assertEqual(settings["difficulty_constant"], 9.1)
        settings.update(beats=32, difficulty_constant=0.0)
        self.assertFalse(migrate_generation_settings(self.config))
        self.assertEqual(settings["beats"], 32)
        self.assertEqual(settings["difficulty_constant"], 0.0)

    def test_audio_requires_one_existing_nonempty_file(self):
        self.config["input_mode"] = "audio"
        name = "夏祭 2026.OGG"
        reference = f"files/audio_files/{name}"
        path = self.root / reference
        for invalid in (
            [],
            [reference, reference],
            [reference],
            ["files/audio_files/../out.ogg"],
            ["files/audio_files/C:out.ogg"],
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.config["audio_files"] = invalid
                self.request()
        self.config["audio_files"] = [reference]
        path.parent.mkdir(parents=True)
        path.touch()
        with self.assertRaisesRegex(ValueError, "非空"):
            self.request()
        path.write_bytes(b"fixture")
        chart = self.request()
        self.assertEqual(chart.audio_path, path.resolve())
        self.assertIn(f"\nWAVE:{name}\n", chart.blank_tja())
        self.config["audio_files"] = ["files/audio_files/file.txt"]
        with self.assertRaisesRegex(ValueError, "音频格式"):
            self.request()

    def test_legacy_config_does_not_enable_video(self):
        self.config.pop("render_video")
        self.assertFalse(self.request().render_video)

    def test_rejects_unrepresentable_headers_and_invalid_numeric_settings(self):
        for key, value in (
            ("title", "曲名\n#START"),
            ("title", "标题//注释"),
            ("title", " "),
            ("course", "unknown"),
            ("level", 11),
            ("level", True),
            ("measures", 0),
            ("measures", 257),
            ("beats", 0),
            ("beats", 1025),
            ("beats", 7.5),
            ("bpm", 0),
            ("bpm", float("inf")),
            ("offset", float("nan")),
        ):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                self.config = defaults(SCHEMA)
                self.config["chart"][key] = value
                self.request()

    def test_all_configured_difficulties_and_numeric_limits(self):
        items = SCHEMA["chart"]["items"]
        for course in items["course"]["options"]:
            self.config["chart"]["course"] = course
            self.assertIn(f"COURSE:{course}\n", self.request().blank_tja())
        for limit in ("min", "max"):
            level = items["level"]["slider"][limit]
            self.config["chart"]["level"] = level
            self.assertEqual(self.request().level, level)
        for beats in (1, 1024):
            self.config["chart"]["beats"] = beats
            self.assertEqual(self.request().beats, beats)

    def test_custom_don_and_ka_sound_files_are_optional_and_validated(self):
        chart = self.request()
        self.assertIsNone(chart.don_sound_path)
        self.assertIsNone(chart.ka_sound_path)

        don_ref = "files/don_sound/arcade_don.ogg"
        ka_ref = "files/ka_sound/arcade_ka.wav"
        don_path = self.root / don_ref
        ka_path = self.root / ka_ref
        don_path.parent.mkdir(parents=True)
        ka_path.parent.mkdir(parents=True)
        don_path.write_bytes(b"OggSfixture")
        ka_path.write_bytes(b"RIFFfixture")

        self.config["don_sound"] = [don_ref]
        self.config["ka_sound"] = [ka_ref]
        chart = self.request()
        self.assertEqual(chart.don_sound_path, don_path.resolve())
        self.assertEqual(chart.ka_sound_path, ka_path.resolve())

        for invalid in (
            [don_ref, don_ref],
            ["files/audio_files/arcade_don.ogg"],
            ["files/don_sound/../escape.wav"],
            ["files/don_sound/bad.txt"],
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.config["don_sound"] = invalid
                self.request()
