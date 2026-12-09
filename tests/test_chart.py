import copy
import json
import tempfile
import unittest
from pathlib import Path

from chart import ChartRequest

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
            title="夏祭　练习", bpm=150.5, level=7, measures=8, offset=-0.125
        )
        chart = self.request()
        self.assertEqual(chart.requirements, self.config["requirements"])
        self.assertTrue(chart.render_video)
        self.assertEqual(
            chart.blank_tja(),
            "TITLE:夏祭　练习\nBPM:150.5\nWAVE:\nOFFSET:-0.125\n\nCOURSE:Oni\nLEVEL:7\n\n"
            "#START\n" + "0,\n" * 8 + "#END\n",
        )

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
            ("bpm", 0),
            ("bpm", float("inf")),
            ("offset", float("nan")),
        ):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                self.config = defaults(SCHEMA)
                self.config["chart"][key] = value
                self.request()

    def test_all_configured_difficulties_and_numeric_slider_limits(self):
        items = SCHEMA["chart"]["items"]
        for course in items["course"]["options"]:
            self.config["chart"]["course"] = course
            self.assertIn(f"COURSE:{course}\n", self.request().blank_tja())
        for key in ("level", "measures"):
            for limit in ("min", "max"):
                self.config["chart"][key] = items[key]["slider"][limit]
                self.assertEqual(
                    getattr(self.request(), key), items[key]["slider"][limit]
                )
