"""语音活动检测的单元测试。"""

import unittest

import numpy as np

from vad import SpeechDetector

SR = 16000
FRAME = 480  # 30 ms


def tone(frames=1, amp=0.1):
    t = np.arange(frames * FRAME) / SR
    return (amp * np.sin(2 * np.pi * 440 * t)).astype(np.float32).reshape(frames, FRAME)


def silence(frames=1):
    return np.zeros((frames, FRAME), dtype=np.float32)


class SpeechDetectorTest(unittest.TestCase):
    def test_pure_silence_never_triggers(self):
        detector = SpeechDetector(sample_rate=SR)
        for frame in silence(100):
            self.assertIsNone(detector.push(frame))
        self.assertIsNone(detector.flush())

    def test_speech_triggers_after_trailing_silence(self):
        detector = SpeechDetector(sample_rate=SR)
        for frame in silence(5):
            detector.push(frame)
        for frame in tone(30):
            self.assertIsNone(detector.push(frame))
        silence_frames = int(round(800 / 30))
        for i, frame in enumerate(silence(silence_frames)):
            result = detector.push(frame)
            if i < silence_frames - 1:
                self.assertIsNone(result)
            else:
                self.assertIsNotNone(result)
        # 预录 + 说话 + 到判定结束为止的静音全部保留（低音量的字尾不会被裁掉）
        self.assertEqual(len(result), (5 + 30 + 27) * FRAME)
        self.assertIsNone(detector.flush())

    def test_quiet_ending_is_kept(self):
        detector = SpeechDetector(sample_rate=SR, pre_roll_ms=0)
        for frame in tone(10):
            detector.push(frame)
        result = None
        for frame in silence(27):
            result = detector.push(frame)
        # 10 帧说话 + 27 帧低音量/静音都保留
        self.assertEqual(len(result), (10 + 27) * FRAME)

    def test_short_speech_is_discarded(self):
        detector = SpeechDetector(sample_rate=SR)
        for frame in tone(5):
            detector.push(frame)
        result = None
        for frame in silence(27):
            result = detector.push(frame)
        self.assertIsNone(result)

    def test_continuous_speech_is_cut_at_max_length(self):
        detector = SpeechDetector(sample_rate=SR, pre_roll_ms=0, max_speech_ms=300)
        result = None
        triggered_at = None
        for i, frame in enumerate(tone(12)):
            result = detector.push(frame)
            if result is not None:
                triggered_at = i + 1
                break
        self.assertEqual(triggered_at, 10)
        self.assertEqual(len(result), 10 * FRAME)

    def test_flush_returns_current_speech(self):
        detector = SpeechDetector(sample_rate=SR, pre_roll_ms=0)
        for frame in tone(10):
            detector.push(frame)
        result = detector.flush()
        self.assertEqual(len(result), 10 * FRAME)
        self.assertIsNone(detector.flush())

    def test_wrong_frame_length_raises(self):
        detector = SpeechDetector(sample_rate=SR)
        with self.assertRaises(ValueError):
            detector.push(np.zeros(100, dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
