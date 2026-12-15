"""音频输入输出的单元测试（只测文件实现，不需要声卡）。"""

import os
import tempfile
import unittest

import numpy as np
import soundfile as sf

from audio_io import WavDirOutput, WavInput


class WavInputTest(unittest.TestCase):
    def test_frames_16k_mono(self):
        data = np.linspace(-0.5, 0.5, 1000, dtype=np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "a.wav")
            sf.write(path, data, 16000)
            frames = list(WavInput(path, 320).frames())
        self.assertEqual([len(f) for f in frames], [320, 320, 320, 320])
        joined = np.concatenate(frames)
        np.testing.assert_allclose(joined[:1000], data, atol=1e-4)
        np.testing.assert_allclose(joined[1000:], 0)

    def test_resamples_other_rate_and_channels(self):
        data = np.zeros((8000, 2), dtype=np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "b.wav")
            sf.write(path, data, 8000)
            frames = list(WavInput(path, 320).frames())
        # 8000 采样点 / 8 kHz = 1 秒，重采样到 16 kHz 后为 16000 采样点，即 50 帧（每帧 320 点）
        self.assertAlmostEqual(len(frames), 50, delta=1)

    def test_missing_file(self):
        with self.assertRaises(FileNotFoundError):
            list(WavInput("not_exist.wav", 320).frames())


class WavDirOutputTest(unittest.TestCase):
    def test_writes_each_reply(self):
        audio = np.full(1600, 0.25, dtype=np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            output = WavDirOutput(tmp)
            first = output.write(audio, 16000)
            second = output.write(audio, 16000)
            output.close()
            self.assertNotEqual(first, second)
            self.assertTrue(os.path.exists(first) and os.path.exists(second))
            data, sr = sf.read(first, dtype="float32")
        self.assertEqual(sr, 16000)
        self.assertEqual(len(data), 1600)
        np.testing.assert_allclose(data, audio, atol=1e-3)


if __name__ == "__main__":
    unittest.main()
