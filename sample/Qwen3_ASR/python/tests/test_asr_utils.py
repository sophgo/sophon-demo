# ==============================================================================
# Copyright (C) 2025 Sophgo Technologies Inc.  All rights reserved.
#
# TPU-MLIR is licensed under the 2-Clause BSD License except for the
# third-party components.
#
# ==============================================================================

"""Qwen3-ASR 纯计算工具的单元测试，不依赖板卡、sail、transformers。

运行方式（在 python/ 目录下）：
    python3 -m unittest discover -s tests -v
"""

import os
import tempfile
import unittest

import numpy as np
import soundfile as sf

from asr_utils import (
    AUDIO_TOKENS_PER_CHUNK,
    AudioTooLongError,
    TextDecoder,
    audio_offsets,
    build_prompt,
    check_audio_slots,
    check_input_length,
    chunk_audio_features,
    decode_attention_mask,
    load_audio,
    pad_position_ids,
    prefill_attention_mask,
    rope_position_ids,
)

MASK = 0xC61C


class FakeProcessor:
    """记录 apply_chat_template 的入参，返回固定模板结果。"""

    def __init__(self):
        self.calls = []

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        self.calls.append((messages, tokenize, add_generation_prompt))
        return "TPL"


class FakeTokenizer:
    """按 token 序列查表的假分词器。"""

    def __init__(self, table):
        self.table = table

    def decode(self, tokens, skip_special_tokens=True):
        return self.table.get(tuple(tokens), "")


class BuildPromptTest(unittest.TestCase):
    def test_build_prompt_default(self):
        processor = FakeProcessor()
        text = build_prompt(processor, "上下文", None)
        self.assertEqual(text, "TPL")
        (messages, tokenize, add_generation_prompt) = processor.calls[0]
        self.assertEqual(messages, [
            {"role": "system", "content": "上下文"},
            {"role": "user", "content": [{"type": "audio", "audio": ""}]},
        ])
        self.assertFalse(tokenize)
        self.assertTrue(add_generation_prompt)

    def test_build_prompt_with_language(self):
        text = build_prompt(FakeProcessor(), "上下文", "Chinese")
        self.assertTrue(text.endswith("language Chinese<asr_text>"))


class RopePositionIdsTest(unittest.TestCase):
    def test_rope_position_ids(self):
        attention_mask = np.array([[1, 1, 1, 1, 0, 1]])
        position_ids = rope_position_ids(attention_mask)
        self.assertEqual(position_ids.shape, (3, 1, 6))
        expected = np.array([0, 1, 2, 3, 1, 4])
        for i in range(3):
            np.testing.assert_array_equal(position_ids[i, 0], expected)


class ChunkAudioFeaturesTest(unittest.TestCase):
    def test_chunk_audio_features(self):
        input_features = np.zeros((1, 128, 20), dtype=np.float32)
        input_features[0, 0, :15] = np.arange(15)
        feature_attention_mask = np.ones((1, 20), dtype=np.int64)
        feature_attention_mask[0, 15:] = 0
        chunks = chunk_audio_features(input_features, feature_attention_mask, 5)
        self.assertEqual(chunks.shape, (3, 128, 5))
        np.testing.assert_array_equal(chunks[0, 0], [0, 1, 2, 3, 4])
        np.testing.assert_array_equal(chunks[1, 0], [5, 6, 7, 8, 9])
        np.testing.assert_array_equal(chunks[2, 0], [10, 11, 12, 13, 14])

    def test_chunk_audio_features_rejects_partial_chunk(self):
        input_features = np.zeros((1, 128, 20), dtype=np.float32)
        feature_attention_mask = np.ones((1, 20), dtype=np.int64)
        feature_attention_mask[0, 14:] = 0
        with self.assertRaises(ValueError):
            chunk_audio_features(input_features, feature_attention_mask, 5)


class AudioOffsetsTest(unittest.TestCase):
    def test_audio_offsets(self):
        input_ids = np.zeros(30, dtype=np.int64)
        input_ids[20] = 99
        offsets = audio_offsets(input_ids, 3, 99)
        self.assertEqual(offsets.dtype, np.int32)
        np.testing.assert_array_equal(offsets, [21, 34, 47])


class CheckAudioSlotsTest(unittest.TestCase):
    def test_check_audio_slots_rejects_overflow(self):
        # 音频起始 token 在下标 20，3 块音频要占 21..60，输入只有 30 个 token 时会越界
        input_ids = np.zeros(30, dtype=np.int64)
        input_ids[20] = 99
        with self.assertRaises(ValueError):
            check_audio_slots(input_ids, 3, 99)

    def test_check_audio_slots_accepts_fit(self):
        input_ids = np.zeros(70, dtype=np.int64)
        input_ids[20] = 99
        check_audio_slots(input_ids, 3, 99)


class CheckInputLengthTest(unittest.TestCase):
    def test_check_input_length_rejects_too_long(self):
        with self.assertRaises(AudioTooLongError) as ctx:
            check_input_length(300, 256)
        self.assertIn("300", str(ctx.exception))
        self.assertIn("256", str(ctx.exception))

    def test_check_input_length_accepts_limit(self):
        check_input_length(256, 256)


class PrefillAttentionMaskTest(unittest.TestCase):
    def test_prefill_attention_mask_static(self):
        mask = prefill_attention_mask(3, 4, False, MASK, np.uint16)
        self.assertEqual(mask.shape, (16,))
        np.testing.assert_array_equal(mask[8:12], [0, 0, 0, MASK])
        np.testing.assert_array_equal(mask[12:], [MASK] * 4)

    def test_prefill_attention_mask_dynamic(self):
        mask = prefill_attention_mask(3, 4, True, MASK, np.uint16)
        np.testing.assert_array_equal(
            mask, [0, MASK, MASK, 0, 0, MASK, 0, 0, 0])


class Fp16MaskTest(unittest.TestCase):
    """fp16 的掩码值 0xF0E2 是浮点数的位模式，不能当成整数写进 float16 数组。"""

    def test_prefill_attention_mask_fp16_keeps_mask_bits(self):
        mask = prefill_attention_mask(1, 2, False, 0xF0E2, np.float16)
        self.assertEqual(mask.dtype, np.float16)
        np.testing.assert_array_equal(mask.view(np.uint16), [0, 0xF0E2, 0xF0E2, 0xF0E2])

    def test_decode_attention_mask_fp16_keeps_mask_bits(self):
        mask = decode_attention_mask(2, 4, 0xF0E2, np.float16)
        self.assertEqual(mask.dtype, np.float16)
        np.testing.assert_array_equal(mask.view(np.uint16), [0, 0xF0E2, 0xF0E2, 0xF0E2, 0])


class PadPositionIdsTest(unittest.TestCase):
    def test_pad_position_ids(self):
        position_ids = np.array([[5, 6], [7, 8], [9, 10]], dtype=np.int64)
        padded = pad_position_ids(position_ids, 4, False, np.int32)
        self.assertEqual(padded.shape, (3, 4))
        self.assertEqual(padded.dtype, np.int32)
        np.testing.assert_array_equal(padded, [[5, 6, 0, 0], [7, 8, 0, 0], [9, 10, 0, 0]])

    def test_pad_position_ids_dynamic(self):
        position_ids = np.array([[[5], [6]], [[7], [8]], [[9], [10]]], dtype=np.int64)
        padded = pad_position_ids(position_ids, 4, True, np.int32)
        np.testing.assert_array_equal(padded, [[5, 6], [7, 8], [9, 10]])


class DecodeAttentionMaskTest(unittest.TestCase):
    def test_decode_attention_mask(self):
        mask = decode_attention_mask(3, 8, MASK, np.uint16)
        self.assertEqual(mask.shape, (9,))
        # 与 chat.cpp 一致：下标 [history_length - 1, seqlen) 为屏蔽值，最后一个元素保持 0
        np.testing.assert_array_equal(mask, [0, 0] + [MASK] * 6 + [0])


class TextDecoderTest(unittest.TestCase):
    def test_push_single_token(self):
        tokenizer = FakeTokenizer({(5,): "你", (5, 5): "你你"})
        decoder = TextDecoder(tokenizer)
        self.assertEqual(decoder.push(5), "你")
        self.assertEqual(decoder.text, "你")

    def test_push_holds_incomplete_utf8(self):
        tokenizer = FakeTokenizer({(7,): "�", (7, 8): "中", (8, 8): "中中"})
        decoder = TextDecoder(tokenizer)
        self.assertIsNone(decoder.push(7))
        self.assertEqual(decoder.text, "")
        self.assertEqual(decoder.push(8), "中")
        self.assertEqual(decoder.text, "中")

    def test_push_resets_on_asr_text(self):
        tokenizer = FakeTokenizer({
            (5,): "你", (5, 5): "你你",
            (3,): "<asr_text>", (3, 3): "<asr_text><asr_text>",
        })
        decoder = TextDecoder(tokenizer)
        decoder.push(5)
        self.assertEqual(decoder.push(3), "\n")
        self.assertEqual(decoder.text, "")
        decoder.push(5)
        self.assertEqual(decoder.text, "你")


class LoadAudioTest(unittest.TestCase):
    def test_load_audio_resamples_and_pads_to_whole_seconds(self):
        # 1.5 秒的 8 kHz 音频重采样后为 24000 个采样点，补齐到 2 秒（32000 点）
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "tone.wav")
            data = np.full(12000, 0.25, dtype=np.float32)
            sf.write(path, data, 8000, subtype="PCM_16")
            audio = load_audio(path)
        self.assertEqual(audio.dtype, np.float32)
        self.assertEqual(audio.shape, (32000,))
        self.assertAlmostEqual(float(audio[100]), 0.25, places=2)
        self.assertEqual(float(audio[30000]), 0.0)

    def test_load_audio_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "empty.wav")
            sf.write(path, np.zeros(0), 16000, subtype="PCM_16")
            with self.assertRaises(ValueError) as ctx:
                load_audio(path)
        self.assertIn("empty.wav", str(ctx.exception))

    def test_load_audio_missing_file(self):
        with self.assertRaises(FileNotFoundError) as ctx:
            load_audio("not_exist.wav")
        self.assertIn("not_exist.wav", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
