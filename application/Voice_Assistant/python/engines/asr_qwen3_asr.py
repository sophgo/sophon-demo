
from ._sample import add_sample_python
from registry import register
from base import ASR


@register("asr", "qwen3_asr")
class Qwen3ASR(ASR):
    """Qwen3-ASR 语音识别，推理代码来自 sample/Qwen3_ASR/python/qwen3_asr.py。"""

    defaults = {
        "config": "sample/Qwen3_ASR/python/config",
        "log_level": "INFO",
    }

    def __init__(self, opts, dev_id):
        super().__init__(opts, dev_id)
        import argparse
        add_sample_python("Qwen3_ASR")
        from qwen3_asr import Qwen3_ASR

        args = argparse.Namespace(model_path=opts["model"], config_path=opts["config"],
                                  devid=dev_id, language=opts.get("language"),
                                  log_level=opts.get("log_level", "INFO"))
        self.engine = Qwen3_ASR(args)
        if opts.get("warmup", True):
            self._warmup()

    def _warmup(self):
        """加载后先识别一段 1 秒的静音。第一次推理需要把内核上传到设备，明显偏慢，
        放在加载阶段完成，之后每轮的耗时才是真实的识别时间。"""
        import os
        import tempfile

        import numpy as np
        import soundfile as sf

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "warmup.wav")
            sf.write(path, np.zeros(self.engine.sample_rate, dtype=np.int16),
                     self.engine.sample_rate)
            try:
                self.engine.transcribe(path, verbose=False)
            except ValueError:
                pass  # 静音可能识别不出内容，预热的目的只是完成第一次推理

    def transcribe(self, audio_path, language=None):
        return self.engine.transcribe(audio_path, language=language, verbose=False)

    def close(self):
        self.engine = None
