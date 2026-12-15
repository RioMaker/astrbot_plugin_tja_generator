import tempfile
import unittest
from importlib import import_module
from pathlib import Path

from test_chart import SCHEMA, defaults
from test_first8 import ROOT, chart_module

page_config = import_module(f"{ROOT.name}.page_config")


class PageConfigTests(unittest.TestCase):
    def setUp(self):
        self.config = defaults(SCHEMA)
        chart_module.migrate_generation_settings(self.config)
        self.schema = page_config.visible_schema(SCHEMA)

    def test_page_schema_and_defaults_exclude_hidden_fields(self):
        self.assertEqual(self.schema.keys(), SCHEMA.keys() - {"generation"})
        self.assertNotIn(
            "generation", page_config.page_defaults(self.config, self.schema)
        )
        with self.assertRaises(ValueError):
            page_config.apply_page_settings(
                self.config, self.schema, {"generation": {"max_concurrent": 8}}
            )
        for group in ("chart", "model", "sampling"):
            fields = SCHEMA[group]["items"]
            self.assertEqual(
                self.schema[group]["items"].keys(),
                {key for key, item in fields.items() if not item.get("invisible")},
            )
        values = page_config.page_defaults(self.config, self.schema)
        self.assertEqual(values["chart"]["beats"], 32)
        self.assertEqual(values["chart"]["difficulty_constant"], 0.0)
        self.assertNotIn("measures", values["chart"])
        self.assertNotIn("source_constant", values["model"])

    def test_page_values_override_only_visible_fields_for_the_current_request(self):
        fields = {
            "requirements": "复合练习",
            "chart": {"title": "本次测试", "course": "Edit", "bpm": 180.25},
            "model": {"pressure": "high", "seed": 42},
            "sampling": {"top_k": 4},
        }
        config = page_config.apply_page_settings(self.config, self.schema, fields)
        for group in ("chart", "model", "sampling"):
            self.assertEqual(config[group], self.config[group] | fields[group])
        self.assertEqual(config["requirements"], "复合练习")
        self.assertNotEqual(config["chart"]["title"], self.config["chart"]["title"])
        for invalid in ({"chart": {"measures": 99}}, {"model": []}, {"extra": 0}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                page_config.apply_page_settings(self.config, self.schema, invalid)

    def test_audio_library_lists_only_nonempty_supported_files(self):
        with tempfile.TemporaryDirectory() as directory:
            data_dir = Path(directory)
            folder = chart_module.audio_directory(data_dir)
            folder.mkdir(parents=True)
            (folder / "测试.OGG").write_bytes(b"fixture")
            (folder / "空音频.wav").touch()
            (folder / "备注.txt").write_bytes(b"fixture")
            (folder / "文件夹.wav").mkdir()
            self.assertEqual(
                chart_module.available_audio(data_dir, ["ogg", "wav"]),
                [{"name": "测试.OGG", "reference": "files/audio_files/测试.OGG"}],
            )

    def test_custom_hit_sound_settings_flow_through_page_config(self):
        fields = {
            "don_sound": ["files/don_sound/arcade_don.wav"],
            "ka_sound": ["files/ka_sound/arcade_ka.ogg"],
        }
        merged = page_config.apply_page_settings(self.config, self.schema, fields)
        self.assertEqual(merged["don_sound"], fields["don_sound"])
        self.assertEqual(merged["ka_sound"], fields["ka_sound"])
        defaults_view = page_config.page_defaults(merged, self.schema)
        self.assertEqual(defaults_view["don_sound"], fields["don_sound"])
        self.assertEqual(defaults_view["ka_sound"], fields["ka_sound"])
