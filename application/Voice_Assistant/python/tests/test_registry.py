"""插件注册表与配置加载的单元测试（不需要设备）。"""

import json
import os
import tempfile
import unittest

from config import load_config, resolve_path, stage_options
from registry import RegistryError, available, create, register


@register("asr", "fake_asr")
class FakeASR:
    defaults = {"model": "default.bmodel", "config": "default_config"}

    def __init__(self, opts, dev_id):
        self.opts = opts
        self.dev_id = dev_id


class RegistryTest(unittest.TestCase):
    def test_register_and_create(self):
        engine = create("asr", "fake_asr", {"config": "my_config"}, dev_id=3)
        self.assertIsInstance(engine, FakeASR)
        self.assertEqual(engine.opts, {"model": "default.bmodel", "config": "my_config"})
        self.assertEqual(engine.dev_id, 3)

    def test_create_unknown_lists_available(self):
        with self.assertRaises(RegistryError) as ctx:
            create("asr", "no_such_asr", {})
        self.assertIn("fake_asr", str(ctx.exception))

    def test_register_duplicate_raises(self):
        with self.assertRaises(RegistryError):
            register("asr", "fake_asr")(FakeASR)

    def test_available_lists_real_plugins(self):
        self.assertIn("qwen3_asr", available("asr"))
        self.assertIn("qwen3_5", available("llm"))
        self.assertIn("vits_chinese", available("tts"))


class ConfigTest(unittest.TestCase):
    def test_stage_options_override(self):
        config = {"asr": {"name": "fake_asr", "model": "a.bmodel"}}
        opts = stage_options(config, "asr", {"model": "b.bmodel"})
        self.assertEqual(opts["name"], "fake_asr")
        self.assertTrue(opts["model"].endswith("b.bmodel"))
        opts["name"] = "changed"
        self.assertEqual(config["asr"]["name"], "fake_asr")

    def test_stage_options_resolves_relative_paths(self):
        config = {"llm": {"name": "qwen3_5", "model": "sample/Qwen3_5/python/qwen3_5.py"}}
        opts = stage_options(config, "llm")
        self.assertTrue(os.path.isabs(opts["model"]))
        self.assertTrue(os.path.exists(opts["model"]))

    def test_resolve_path(self):
        self.assertEqual(resolve_path("/abs/path"), "/abs/path")
        resolved = resolve_path("sample/Qwen3_5/python/qwen3_5.py")
        self.assertTrue(os.path.isabs(resolved))
        self.assertTrue(os.path.exists(resolved))

    def test_load_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "c.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump({"asr": {"name": "fake_asr"}}, f)
            self.assertEqual(load_config(path)["asr"]["name"], "fake_asr")


if __name__ == "__main__":
    unittest.main()
