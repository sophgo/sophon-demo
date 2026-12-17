"""实时主流程的单元测试（假插件、假输入输出，不需要设备）。"""

import unittest

import numpy as np

from realtime_assistant import RealtimeRunner

SR = 16000
FRAME = 480


class FakeASR:
    def __init__(self, fail_first=False):
        self.calls = []
        self.closed = False
        self.fail_first = fail_first

    def transcribe(self, audio_path, language=None):
        self.calls.append(audio_path)
        if self.fail_first and len(self.calls) == 1:
            raise RuntimeError("识别失败")
        return "识别结果"

    def close(self):
        self.closed = True


class FakeLLM:
    def __init__(self, deltas=("你好。", "世界！")):
        self.deltas = deltas
        self.inputs = []
        self.closed = False

    def generate(self, text):
        self.inputs.append(text)
        for delta in self.deltas:
            yield delta

    def reset(self):
        pass

    def close(self):
        self.closed = True


class FakeTTS:
    def __init__(self, fail_text=None):
        self.texts = []
        self.closed = False
        self.fail_text = fail_text
        self.failed_once = False

    def synthesize(self, text):
        self.texts.append(text)
        if self.fail_text is not None and text == self.fail_text and not self.failed_once:
            self.failed_once = True
            raise RuntimeError("合成失败")
        return np.full(1600, 0.1, dtype=np.float32), 16000

    def close(self):
        self.closed = True


class FakeOutput:
    def __init__(self):
        self.writes = []
        self.closed = False

    def write(self, audio, sample_rate):
        self.writes.append((len(audio), sample_rate))
        return f"out_{len(self.writes)}.wav"

    def close(self):
        self.closed = True


class FakeDetector:
    """每收到一个标记为 speech 的帧就返回一段语音。"""

    def __init__(self):
        self.pending = []

    def push(self, frame):
        if frame[0] > 0.5:
            return np.full(FRAME, 0.1, dtype=np.float32)
        return None

    def flush(self):
        if self.pending:
            return self.pending.pop()
        return None


def frames(markers):
    for marker in markers:
        yield np.array([marker] + [0.0] * (FRAME - 1), dtype=np.float32)


def make_runner(**kwargs):
    events = []
    asr = kwargs.pop("asr", None) or FakeASR()
    llm = kwargs.pop("llm", None) or FakeLLM()
    tts = kwargs.pop("tts", None) or FakeTTS()
    output = kwargs.pop("output", None) or FakeOutput()
    runner = RealtimeRunner(asr, llm, tts, output, FakeDetector(),
                            on_event=lambda kind, **data: events.append((kind, data)), **kwargs)
    return runner, events, asr, llm, tts, output


class RealtimeRunnerTest(unittest.TestCase):
    def test_two_utterances_two_rounds(self):
        runner, events, asr, llm, tts, output = make_runner()
        runner.run(frames([0.0, 1.0, 0.0, 1.0]))
        self.assertEqual(len(asr.calls), 2)
        self.assertEqual(llm.inputs, ["识别结果", "识别结果"])
        self.assertEqual(tts.texts, ["你好。", "世界！", "你好。", "世界！"])
        self.assertEqual(len(output.writes), 4)
        kinds = [kind for kind, _ in events]
        self.assertEqual(kinds.count("utterance"), 2)
        self.assertEqual(kinds.count("asr"), 2)

    def test_flush_processes_remaining_speech(self):
        runner, events, asr, llm, tts, output = make_runner()
        runner.detector.pending.append(np.full(FRAME, 0.1, dtype=np.float32))
        runner.run(frames([0.0]))
        self.assertEqual(len(asr.calls), 1)
        self.assertEqual(len(output.writes), 2)

    def test_asr_failure_does_not_stop_next_utterance(self):
        asr = FakeASR(fail_first=True)
        runner, events, _, _, _, output = make_runner(asr=asr)
        runner.run(frames([1.0, 1.0]))
        self.assertEqual(len(asr.calls), 2)
        self.assertEqual(len(output.writes), 2)
        self.assertTrue(any(kind == "error" for kind, _ in events))

    def test_tts_failure_skips_sentence_and_continues(self):
        tts = FakeTTS(fail_text="你好。")
        runner, events, _, _, _, output = make_runner(tts=tts)
        runner.run(frames([1.0]))
        self.assertEqual(tts.texts, ["你好。", "世界！"])
        self.assertEqual(len(output.writes), 1)
        self.assertTrue(any(kind == "error" for kind, _ in events))

    def test_text_without_punctuation_is_flushed_to_tts(self):
        llm = FakeLLM(deltas=("没有标点的回答",))
        runner, _, _, _, tts, output = make_runner(llm=llm)
        runner.run(frames([1.0]))
        self.assertEqual(tts.texts, ["没有标点的回答"])
        self.assertEqual(len(output.writes), 1)

    def test_tts_overlaps_with_llm_generation(self):
        """第一句合成期间语言模型仍在解码下一段，合成与解码并行进行。"""
        import threading
        import time

        first_sentence_started = threading.Event()
        release_llm = threading.Event()

        class BlockingLLM(FakeLLM):
            def generate(self, text):
                yield "第一句。"
                # 等 TTS 真正开始合成第一句后再产出下一段，模拟解码与合成重叠
                if not first_sentence_started.wait(2.0):
                    raise RuntimeError("TTS 未在解码第二句前开始合成")
                yield "第二句。"
                release_llm.set()

        class SlowTTS(FakeTTS):
            def synthesize(self, text):
                if text == "第一句。":
                    first_sentence_started.set()
                    release_llm.wait(2.0)
                return super().synthesize(text)

        runner, _, _, _, tts, output = make_runner(llm=BlockingLLM(), tts=SlowTTS())
        start = time.time()
        runner.run(frames([1.0]))
        self.assertLess(time.time() - start, 5.0)
        self.assertEqual(tts.texts, ["第一句。", "第二句。"])
        self.assertEqual(len(output.writes), 2)

    def test_tts_failure_does_not_break_remaining_sentences(self):
        tts = FakeTTS(fail_text="第一句。")
        runner, events, _, _, _, output = make_runner(
            llm=FakeLLM(deltas=("第一句。", "第二句。")), tts=tts)
        runner.run(frames([1.0]))
        self.assertEqual(tts.texts, ["第一句。", "第二句。"])
        self.assertEqual(len(output.writes), 1)
        self.assertTrue(any(kind == "error" for kind, _ in events))

    def test_close_releases_in_reverse_order(self):
        order = []

        class Recorder:
            def __init__(self, name, inner):
                self.name = name
                self.inner = inner

            def __getattr__(self, item):
                return getattr(self.inner, item)

            def close(self):
                order.append(self.name)
                self.inner.close()

        asr, llm, tts = FakeASR(), FakeLLM(), FakeTTS()
        output = FakeOutput()
        runner = RealtimeRunner(Recorder("asr", asr), Recorder("llm", llm),
                                Recorder("tts", tts), output, FakeDetector())
        runner.close()
        self.assertEqual(order, ["tts", "llm", "asr"])
        self.assertTrue(asr.closed and llm.closed and tts.closed and output.closed)


if __name__ == "__main__":
    unittest.main()
