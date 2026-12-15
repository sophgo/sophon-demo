import argparse
import logging
import os

import numpy as np

from ._sample import add_sample_python, sample_dir
from registry import register
from base import TTS
from text_utils import clean_for_tts, split_by_punctuation


@register("tts", "vits_chinese")
class VITSChinese(TTS):
    """VITS 中文语音合成，推理代码来自 sample/VITS_CHINESE/python/vits_infer_sail.py。"""

    defaults = {}

    def __init__(self, opts, dev_id):
        super().__init__(opts, dev_id)
        add_sample_python("VITS_CHINESE")
        # VITS 的文本前处理用相对路径读取 python/bert 和 python/text，构造时需要切到例程目录
        cwd = os.getcwd()
        os.chdir(sample_dir("VITS_CHINESE"))
        try:
            import vits_infer_sail
            args = argparse.Namespace(vits_model=opts["model"], bert_model=opts["bert"],
                                      dev_id=dev_id)
            self.engine = vits_infer_sail.VITS(args)
        finally:
            os.chdir(cwd)

    def synthesize(self, text):
        """按标点把文字分成若干段分别合成，再拼接成一段音频。"""
        text = clean_for_tts(text)
        pieces = [p for p in split_by_punctuation(text, self._max_piece_length()) if p.strip()]
        if not pieces:
            raise ValueError("没有可合成的文字")
        logging.getLogger("VITS").info("TTS 文本分段：%s", pieces)
        audio = np.concatenate([np.asarray(self.engine(p), dtype=np.float32) for p in pieces])
        return audio, self.engine.sample_rate

    def _max_piece_length(self):
        # 与 sample/VITS_CHINESE 的 python 例程一致
        return int(self.engine.max_length / 2 - 5)

    def close(self):
        if self.engine is not None:
            self.engine.close()
            self.engine = None
