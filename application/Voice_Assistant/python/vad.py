"""基于能量的语音活动检测：把连续的音频帧切成一句一句的语音。"""

from collections import deque

import numpy as np


class SpeechDetector:
    """检测说话的开始和结束。

    输入为 float32 单声道音频帧（每帧 frame_ms 毫秒）。连续 start_frames 帧的能量
    达到阈值判为开始说话，之后连续静音达到 silence_ms 判为说完，返回整段语音。
    过短的语音（不足 min_speech_ms）丢弃，过长的语音（达到 max_speech_ms）强制截断返回。
    说话开始前保留 pre_roll_ms 的音频，避免句首被切掉。
    """

    def __init__(self, sample_rate=16000, frame_ms=30, energy_threshold=0.01,
                 start_frames=3, silence_ms=800, min_speech_ms=300,
                 max_speech_ms=15000, pre_roll_ms=300):
        self.sample_rate = sample_rate
        self.frame_ms = frame_ms
        self.frame_samples = int(round(sample_rate * frame_ms / 1000))
        self.energy_threshold = energy_threshold
        self.start_frames = start_frames
        self.silence_frames_needed = max(1, int(round(silence_ms / frame_ms)))
        self.min_frames = max(1, int(round(min_speech_ms / frame_ms)))
        self.max_frames = max(1, int(round(max_speech_ms / frame_ms)))
        self.pre_roll_frames = max(0, int(round(pre_roll_ms / frame_ms)))
        self._pre_roll = deque(maxlen=self.pre_roll_frames) if self.pre_roll_frames else None
        self._reset_utterance()

    def _reset_utterance(self):
        self._in_speech = False
        self._voiced_run = 0
        self._silence_run = 0
        self._frames = []
        self._run_frames = []

    def _is_voiced(self, frame):
        rms = float(np.sqrt(np.mean(np.square(frame, dtype=np.float64))))
        return rms >= self.energy_threshold

    def push(self, frame):
        """送入一帧音频，一句话结束时返回整段 float32 音频，否则返回 None。"""
        frame = np.asarray(frame, dtype=np.float32)
        if frame.ndim != 1 or len(frame) != self.frame_samples:
            raise ValueError(f"每帧应为 {self.frame_samples} 个采样点（{self.frame_ms} ms），实际为 {frame.shape}")
        voiced = self._is_voiced(frame)

        if not self._in_speech:
            if self._pre_roll is not None:
                self._pre_roll.append(frame)
            if voiced:
                self._voiced_run += 1
                self._run_frames.append(frame)
            else:
                self._voiced_run = 0
                self._run_frames = []
            if self._voiced_run >= self.start_frames:
                self._in_speech = True
                self._frames = list(self._pre_roll) if self._pre_roll is not None else list(self._run_frames)
                self._silence_run = 0
                self._run_frames = []
            return None

        self._frames.append(frame)
        self._silence_run = 0 if voiced else self._silence_run + 1

        if len(self._frames) >= self.max_frames:
            return self._finish()
        if self._silence_run >= self.silence_frames_needed:
            return self._finish()
        return None

    def flush(self):
        """输入结束时调用：把正在说的话作为一段语音返回；没有则可以返回 None。"""
        if not self._in_speech:
            return None
        return self._finish()

    def _finish(self):
        frames = self._frames
        # 不裁剪末尾的低音量帧：轻声的字尾能量可能低于阈值，裁掉会丢字。
        # 多带一点的静音对识别没有影响。
        voiced_count = sum(1 for frame in frames if self._is_voiced(frame))
        self._reset_utterance()
        if self._pre_roll is not None:
            self._pre_roll.clear()
        # 过短的语音（按真正有声的帧数计算，不含预录）丢弃
        if voiced_count < self.min_frames:
            return None
        return np.concatenate(frames).astype(np.float32)
