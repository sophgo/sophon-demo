"""网页界面的单元测试（Flask 测试客户端 + 假主流程，不需要设备）。"""

import io
import os
import tempfile
import unittest

from webui import create_app


class FakePipeline:
    def __init__(self):
        self.calls = []
        self.reset_called = False

    def run(self, audio_path=None, text=None, wav_path=None):
        self.calls.append({"audio_path": audio_path, "text": text, "wav_path": wav_path})
        with open(wav_path, "wb") as f:
            f.write(b"RIFF-dummy")
        return {"asr_text": text or "识别文字", "answer": "回答内容",
                "asr_sec": 0.1, "llm_sec": 0.2, "ftl": 0.05, "tts_sec": 0.3}

    def reset(self):
        self.reset_called = True


class FailingPipeline(FakePipeline):
    def run(self, **kwargs):
        raise RuntimeError("模型出错")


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