"""音频输入与输出：文件模拟与麦克风/喇叭。

麦克风、喇叭使用 sounddevice，只在真正创建时才导入，因此没有安装 sounddevice
的机器也可以使用文件模式并运行单元测试。
"""

import os
import queue
import time

import numpy as np
import soundfile as sf

from wav_io import write_wav

SAMPLE_RATE = 16000


def _to_mono_16k(path):
    """读取 wav，转成 16 kHz 单声道 float32 数组。"""
    data, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    data = data.mean(axis=1)
    if sample_rate != SAMPLE_RATE and len(data) > 0:
        import librosa
        data = librosa.resample(data, orig_sr=sample_rate, target_sr=SAMPLE_RATE)
    return data.astype(np.float32)


class WavInput:
    """用 wav 文件模拟麦克风：按帧依次给出音频。"""

    def __init__(self, path, frame_samples, realtime=False):
        if not os.path.exists(path):
            raise FileNotFoundError(f"找不到音频文件：{path}")
        self.path = path
        self.frame_samples = frame_samples
        self.realtime = realtime
        self.frame_seconds = frame_samples / SAMPLE_RATE
        self._closed = False

    def frames(self):
        data = _to_mono_16k(self.path)
        start = time.time()
        for index, begin in enumerate(range(0, len(data), self.frame_samples)):
            frame = data[begin:begin + self.frame_samples]
            if len(frame) < self.frame_samples:
                frame = np.pad(frame, (0, self.frame_samples - len(frame)))
            if self.realtime:
                delay = start + (index + 1) * self.frame_seconds - time.time()
                if delay > 0:
                    time.sleep(delay)
            yield frame

    def close(self):
        self._closed = True


class WavDirOutput:
    """把每段合成好的语音存成 wav 文件，用于没有喇叭的设备上调试。"""

    def __init__(self, directory):
        os.makedirs(directory, exist_ok=True)
        self.directory = directory
        self.count = 0

    def write(self, audio, sample_rate):
        self.count += 1
        path = os.path.join(self.directory, f"reply_{self.count:04d}.wav")
        write_wav(path, audio, sample_rate)
        return path

    def close(self):
        pass


class MicInput:
    """从麦克风持续采集 16 kHz 单声道音频帧。"""

    def __init__(self, frame_samples, device=None, sample_rate=SAMPLE_RATE):
        self.frame_samples = frame_samples
        self.device = device
        self.sample_rate = sample_rate
        self._queue = queue.Queue()
        self._stream = None

    def frames(self):
        import sounddevice as sd

        def callback(indata, frames, time_info, status):
            self._queue.put(indata[:, 0].copy())

        self._stream = sd.InputStream(samplerate=self.sample_rate, channels=1,
                                      dtype="float32", blocksize=self.frame_samples,
                                      device=self.device, callback=callback)
        self._stream.start()
        try:
            while True:
                frame = self._queue.get()
                if frame is None:
                    break
                yield frame
        finally:
            self.close()

    def close(self):
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            finally:
                self._stream = None
        self._queue.put(None)


class SpeakerOutput:
    """通过喇叭依次播放合成好的语音。"""

    def __init__(self, device=None):
        self.device = device

    def write(self, audio, sample_rate):
        import sounddevice as sd
        sd.play(np.asarray(audio, dtype=np.float32), samplerate=sample_rate,
                device=self.device, blocking=True)

    def close(self):
        try:
            import sounddevice as sd
            sd.stop()
        except Exception:
            pass
