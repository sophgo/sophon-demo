"""音频文件读写。"""

import numpy as np
import soundfile as sf


def write_wav(path, audio, sample_rate):
    """把 float32 单声道音频写成 16 位 wav 文件。"""
    audio = np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0)
    sf.write(path, audio, sample_rate, subtype="PCM_16")
