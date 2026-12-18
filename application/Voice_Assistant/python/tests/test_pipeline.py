"""主流程与文本处理的单元测试（用假的 ASR / LLM / TTS，不需要设备）。"""

import os
import tempfile
import unittest

import numpy as np
import soundfile as sf

from pipeline import Pipeline
from text_utils import clean_for_tts, split_by_punctuation
from wav_io import write_wav


class FakeASR:
    def __init__(self):
        self.closed = False

    def transcribe(self, audio_path, language=None):
        return "识别出的文字"

    def close(self):
        self.closed = True


class FakeLLM:
    def __init__(self):
        self.reset_called = False
        self.inputs = []
        self.closed = False

    def generate(self, text):
        self.inputs.append(text)
        yield "回答"
        yield "内容"

    def reset(self):
        self.reset_called = True

    def close(self):
        self.closed = True


class FakeTTS:
    def __init__(self):
        self.closed = False

    def synthesize(self, text):
        return np.zeros(16000, dtype=np.float32), 16000

    def close(self):
        self.closed = True


class PipelineTest(unittest.TestCase):
    def test_run_full_chain(self):
        events = []
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = os.path.join(tmp, "out.wav")
            pipeline = Pipeline(FakeASR(), FakeLLM(), FakeTTS(), on_event=lambda k, **d: events.append(k))
            result = pipeline.run("x.wav", wav_path=wav_path)
            audio, sample_rate = sf.read(wav_path)
        self.assertEqual(events, ["asr", "answer_delta", "answer_delta", "answer", "tts"])
        self.assertEqual(result["asr_text"], "识别出的文字")
        self.assertEqual(result["answer"], "回答内容")
        self.assertEqual(result["wav_path"], wav_path)
        for key in ("asr_sec", "llm_sec", "ftl", "tts_sec"):
            self.assertIsInstance(result[key], float)
        self.assertEqual(sample_rate, 16000)
        self.assertEqual(len(audio), 16000)

    def test_run_uses_on_event_override(self):
        events = []
        pipeline = Pipeline(FakeASR(), FakeLLM(), FakeTTS(),
                            on_event=lambda k, **d: events.append(("default", k)))
        pipeline.run(text="你好", on_event=lambda k, **d: events.append(("override", k)))
        self.assertEqual(events, [("override", "answer_delta"), ("override", "answer_delta"),
                                  ("override", "answer"), ("override", "tts")])

    def test_run_text_only(self):
        events = []
        llm = FakeLLM()
        pipeline = Pipeline(None, llm, None, on_event=lambda k, **d: events.append(k))
        result = pipeline.run(text="你好")
        self.assertNotIn("asr", events)
        self.assertEqual(result["asr_text"], "你好")
        self.assertEqual(llm.inputs, ["你好"])
        self.assertIsNone(result["wav_path"])

    def test_pipeline_without_asr_needs_text(self):
        with self.assertRaises(ValueError):
            Pipeline(None, FakeLLM(), FakeTTS()).run("x.wav")

    def test_run_without_tts(self):
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = os.path.join(tmp, "out.wav")
            result = Pipeline(FakeASR(), FakeLLM(), None).run("x.wav", wav_path=wav_path)
            self.assertFalse(os.path.exists(wav_path))
        self.assertEqual(result["answer"], "回答内容")

    def test_run_asr_only(self):
        events = []
        result = Pipeline(FakeASR(), None, None, on_event=lambda k, **d: events.append(k)).run("x.wav")
        self.assertEqual(result["asr_text"], "识别出的文字")
        self.assertEqual(result["answer"], "")
        self.assertEqual(events, ["asr"])

    def test_run_without_llm_synthesizes_input_text(self):
        synthesized = []

        class RecordingTTS(FakeTTS):
            def synthesize(self, text):
                synthesized.append(text)
                return super().synthesize(text)

        Pipeline(None, None, RecordingTTS()).run(text="你好", wav_path="unused.wav")
        self.assertEqual(synthesized, ["你好"])

    def test_reset_clears_conversation(self):
        llm = FakeLLM()
        pipeline = Pipeline(FakeASR(), llm, None)
        pipeline.reset()
        self.assertTrue(llm.reset_called)

    def test_close_releases_every_engine_in_reverse_order(self):
        order = []

        def recorder(name, cls):
            class Recording(cls):
                def close(self):
                    order.append(name)
                    super().close()
            return Recording()

        pipeline = Pipeline(recorder("asr", FakeASR), recorder("llm", FakeLLM),
                            recorder("tts", FakeTTS))
        pipeline.close()
        self.assertEqual(order, ["tts", "llm", "asr"])


class TextUtilsTest(unittest.TestCase):
    def test_clean_for_tts(self):
        cleaned = clean_for_tts("**你好**，世界！`code` 😀 #标题#")
        self.assertIn("你好，世界！code", cleaned)
        for symbol in ("*", "`", "#", "😀"):
            self.assertNotIn(symbol, cleaned)

    def test_split_by_punctuation(self):
        text = "今天天气很好，我们一起去公园散步吧，然后吃饭。"
        pieces = split_by_punctuation(text, 8)
        self.assertEqual("".join(pieces), text)
        for piece in pieces:
            self.assertLessEqual(len(piece), 9)

    def test_split_short_text(self):
        self.assertEqual(split_by_punctuation("你好。", 8), ["你好。"])


class WavIoTest(unittest.TestCase):
    def test_write_wav(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "a.wav")
            write_wav(path, np.zeros(100, dtype=np.float32), 16000)
            audio, sample_rate = sf.read(path)
        self.assertEqual((len(audio), sample_rate), (100, 16000))


if __name__ == "__main__":
    unittest.main()
