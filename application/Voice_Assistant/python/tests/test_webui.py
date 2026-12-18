"""网页界面的单元测试（Flask 测试客户端 + 假主流程，不需要设备）。"""

import io
import json
import os
import tempfile
import unittest

from webui import create_app


class FakePipeline:
    def __init__(self):
        self.calls = []
        self.reset_called = False

    def run(self, audio_path=None, text=None, wav_path=None, on_event=None):
        self.calls.append({"audio_path": audio_path, "text": text, "wav_path": wav_path})
        emit = on_event or (lambda kind, **data: None)
        emit("asr", text=text or "识别文字", seconds=0.1)
        emit("answer_delta", text="回答")
        emit("answer_delta", text="内容")
        emit("answer", text="回答内容", seconds=0.2, ftl=0.05)
        emit("tts", seconds=0.3, audio_seconds=1.0, wav_path=wav_path)
        with open(wav_path, "wb") as f:
            f.write(b"RIFF-dummy")
        return {"asr_text": text or "识别文字", "answer": "回答内容",
                "asr_sec": 0.1, "llm_sec": 0.2, "ftl": 0.05, "tts_sec": 0.3}

    def reset(self):
        self.reset_called = True


class FailingPipeline(FakePipeline):
    def run(self, **kwargs):
        raise RuntimeError("模型出错")


def parse_sse(text):
    events = []
    for chunk in text.split("\n\n"):
        for line in chunk.split("\n"):
            if line.startswith("data: "):
                events.append(json.loads(line[len("data: "):]))
    return events


class WebuiTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.pipeline = FakePipeline()
        self.app = create_app(self.pipeline, self.tmp.name)
        self.client = self.app.test_client()

    def tearDown(self):
        self.tmp.cleanup()

    def test_index_page(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn("Voice", response.get_data(as_text=True))

    def test_chat_with_text(self):
        response = self.client.post("/api/chat", json={"text": "你好"})
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertEqual(data["answer"], "回答内容")
        self.assertEqual(data["asr_text"], "你好")
        self.assertTrue(data["audio_url"].startswith("/outputs/"))
        self.assertEqual(self.pipeline.calls[0]["text"], "你好")
        # 回答音频可以通过返回的地址下载
        audio = self.client.get(data["audio_url"])
        self.assertEqual(audio.status_code, 200)
        self.assertEqual(audio.data, b"RIFF-dummy")
        audio.close()

    def test_chat_with_audio_upload(self):
        audio = io.BytesIO(b"RIFF....WAVEfake")
        response = self.client.post("/api/chat",
                                    data={"audio": (audio, "test.wav")},
                                    content_type="multipart/form-data")
        self.assertEqual(response.status_code, 200)
        call = self.pipeline.calls[0]
        self.assertIsNotNone(call["audio_path"])
        self.assertIsNone(call["text"])
        self.assertFalse(os.path.exists(call["audio_path"]))  # 临时文件已清理
        data = response.get_json()
        self.assertEqual(data["asr_text"], "识别文字")

    def test_chat_without_input_returns_400(self):
        response = self.client.post("/api/chat", json={})
        self.assertEqual(response.status_code, 400)
        self.assertIn("error", response.get_json())

    def test_chat_stream_emits_deltas_and_done(self):
        response = self.client.post("/api/chat/stream", json={"text": "你好"})
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.content_type.startswith("text/event-stream"))
        events = parse_sse(response.get_data(as_text=True))
        kinds = [e["type"] for e in events]
        self.assertEqual(kinds, ["asr", "answer_delta", "answer_delta", "answer", "tts", "done"])
        self.assertEqual("".join(e["text"] for e in events if e["type"] == "answer_delta"), "回答内容")
        done = events[-1]
        self.assertEqual(done["answer"], "回答内容")
        self.assertEqual(done["asr_text"], "你好")
        self.assertTrue(done["audio_url"].startswith("/outputs/"))
        audio = self.client.get(done["audio_url"])
        self.assertEqual(audio.data, b"RIFF-dummy")
        audio.close()

    def test_chat_stream_without_input_returns_400(self):
        response = self.client.post("/api/chat/stream", json={})
        self.assertEqual(response.status_code, 400)

    def test_chat_stream_pipeline_error_reports_event(self):
        app = create_app(FailingPipeline(), self.tmp.name)
        response = app.test_client().post("/api/chat/stream", json={"text": "你好"})
        self.assertEqual(response.status_code, 200)
        events = parse_sse(response.get_data(as_text=True))
        self.assertEqual(events[-1], {"type": "error", "error": "模型出错"})

    def test_reset(self):
        response = self.client.post("/api/reset")
        self.assertEqual(response.status_code, 200)
        self.assertTrue(self.pipeline.reset_called)

    def test_pipeline_error_returns_500_json(self):
        app = create_app(FailingPipeline(), self.tmp.name)
        response = app.test_client().post("/api/chat", json={"text": "你好"})
        self.assertEqual(response.status_code, 500)
        self.assertIn("模型出错", response.get_json()["error"])


if __name__ == "__main__":
    unittest.main()