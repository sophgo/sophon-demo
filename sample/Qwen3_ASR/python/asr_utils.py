# ==============================================================================
# Copyright (C) 2025 Sophgo Technologies Inc.  All rights reserved.
#
# TPU-MLIR is licensed under the 2-Clause BSD License except for the
# third-party components.
#
# ==============================================================================

"""Qwen3-ASR 的纯计算工具：提示词、音频分块、位置编码、注意力掩码、文本解码。

本模块只依赖 numpy（load_audio 在调用时才导入 librosa），可以脱离板卡运行单元测试。
计算规则与 LLM-TPU 上游 models/Qwen3_ASR/python_demo/pipeline.py 和 chat.cpp 保持一致。
"""

import numpy as np

# 每个音频特征块（audio 网络一次处理的帧数）对应的音频 token 数
AUDIO_TOKENS_PER_CHUNK = 13

# 提示词（对话模板 + 结束符）占用的 token 数，仅用于估算可接受的最长音频
PROMPT_TOKEN_BUDGET = 25


def _new_mask(length, mask_value, dtype):
    """新建掩码数组。fp16 的掩码值是浮点数的位模式（如 0xF0E2），按 uint16 写入才能保持不变。"""
    return np.full(length, mask_value, dtype=np.uint16 if np.dtype(dtype) == np.float16 else dtype)


def _view_mask(attention_mask, dtype):
    if np.dtype(dtype) == np.float16:
        return attention_mask.view(np.float16)
    return attention_mask


class AudioTooLongError(ValueError):
    """音频对应的 token 数超过模型单次输入上限。"""


def build_prompt(processor, context, language):
    """生成对话模板文本；language 不为 None 时追加强制语言指令。"""
    messages = [
        {"role": "system", "content": context},
        {"role": "user", "content": [{"type": "audio", "audio": ""}]},
    ]
    text = processor.apply_chat_template(messages,
                                         tokenize=False,
                                         add_generation_prompt=True)
    if language is not None:
        text = text + f"language {language}<asr_text>"
    return text


def load_audio(audio_path, sample_rate=16000):
    """读取音频并重采样到 sample_rate，返回 float32 一维数组。

    音频长度补齐到整秒（不足一秒的部分补静音）：模型按整秒的音频块处理，
    截断会丢掉结尾的字，补齐不会。
    """
    import librosa
    y, _ = librosa.load(audio_path, sr=sample_rate)
    y = y.astype(np.float32)
    if len(y) == 0:
        raise ValueError(f"音频为空：{audio_path}")
    remainder = len(y) % sample_rate
    if remainder:
        y = np.pad(y, (0, sample_rate - remainder))
    return y


def rope_position_ids(attention_mask):
    """由注意力掩码得到 M-RoPE 位置编码，形状 [3, 1, L]。"""
    attention_mask = np.asarray(attention_mask)
    position_ids = attention_mask.cumsum(-1, dtype=np.int64) - 1
    position_ids = np.where(attention_mask == 0, 1, position_ids)
    return np.repeat(position_ids[None, :, :], 3, axis=0)


def chunk_audio_features(input_features, feature_attention_mask, audio_length):
    """把有效音频特征切成 audio_length 帧一块，返回 [块数, 通道数, audio_length]。"""
    input_features = np.asarray(input_features)
    valid_frames = int(np.sum(feature_attention_mask))
    if valid_frames % audio_length != 0:
        raise ValueError(
            f"有效音频帧数 {valid_frames} 不是 audio_length {audio_length} 的整数倍")
    features = input_features[:, :, :valid_frames]
    chunks = features.reshape(features.shape[1], -1, audio_length).transpose(1, 0, 2)
    return np.ascontiguousarray(chunks)


def audio_offsets(input_ids, num_chunks, audio_bos_id):
    """每个音频块输出写入隐藏状态缓冲区的 token 偏移。"""
    bos_positions = np.where(np.asarray(input_ids) == audio_bos_id)[0]
    if bos_positions.size == 0:
        raise ValueError(f"输入中没有音频起始 token（id={audio_bos_id}）")
    bos_offset = int(bos_positions[0])
    offsets = np.arange(num_chunks, dtype=np.int32) * AUDIO_TOKENS_PER_CHUNK
    return offsets + bos_offset + 1


def check_audio_slots(input_ids, num_chunks, audio_bos_id):
    """检查音频编码输出要写入的位置没有超出输入 token 的范围。"""
    bos_positions = np.where(np.asarray(input_ids) == audio_bos_id)[0]
    if bos_positions.size == 0:
        raise ValueError(f"输入中没有音频起始 token（id={audio_bos_id}）")
    end = int(bos_positions[0]) + 1 + num_chunks * AUDIO_TOKENS_PER_CHUNK
    if end > len(input_ids):
        raise ValueError(
            f"音频占位不匹配：{num_chunks} 块音频需要写到第 {end} 个 token，"
            f"但输入只有 {len(input_ids)} 个，请确认 config 与 bmodel 是否配套")


def check_input_length(token_len, max_input_length):
    """token 数超过上限时抛出 AudioTooLongError。"""
    if token_len > max_input_length:
        seconds = (max_input_length - PROMPT_TOKEN_BUDGET) / AUDIO_TOKENS_PER_CHUNK
        raise AudioTooLongError(
            f"音频过长：需要 {token_len} 个 token，模型上限 {max_input_length}"
            f"（约 {seconds:.1f} 秒音频）")


def prefill_attention_mask(token_length, max_input_length, is_dynamic, mask_value, dtype):
    """prefill 阶段的因果掩码（一维）。动态模型为 token_length^2，静态模型为 max_input_length^2。"""
    size = token_length if is_dynamic else max_input_length
    if token_length > size:
        raise AudioTooLongError(
            f"token 数 {token_length} 超过模型单次输入上限 {max_input_length}")
    attention_mask = _new_mask(size * size, mask_value, dtype)
    for row in range(token_length):
        attention_mask[row * size:row * size + row + 1] = 0
    return _view_mask(attention_mask, dtype)


def pad_position_ids(position_ids, max_input_length, is_dynamic, dtype):
    """位置编码整理为 [3, L]；静态模型补零到 max_input_length，动态模型保持原长度。"""
    position_ids = np.asarray(position_ids).reshape(3, -1)
    if is_dynamic:
        return position_ids.astype(dtype)
    ori_length = position_ids.shape[1]
    padded = np.zeros((3, max_input_length), dtype=dtype)
    padded[:, :ori_length] = position_ids
    return padded


def decode_attention_mask(history_length, seqlen, mask_value, dtype):
    """decode 阶段的注意力掩码，长度 seqlen + 1，下标 [history_length - 1, seqlen) 为屏蔽值。"""
    attention_mask = _new_mask(seqlen + 1, 0, dtype)
    attention_mask[history_length - 1:seqlen] = mask_value
    return _view_mask(attention_mask, dtype)


class TextDecoder:
    """逐 token 累积并解码识别文本，规则与上游 pipeline.py 的解码循环一致。"""

    ASR_TEXT_TAG = "<asr_text>"

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self._pending = []
        self._text = ""

    @property
    def text(self):
        return self._text

    def push(self, token):
        """送入一个新 token，返回本次可打印的文本；暂不能完整解码时返回 None。"""
        self._pending.append(token)
        word = self.tokenizer.decode(self._pending, skip_special_tokens=True)
        if "�" in word:
            return None
        if len(self._pending) == 1:
            pre_word = word
            word = self.tokenizer.decode([token, token], skip_special_tokens=True)[len(pre_word):]
        self._pending = []
        self._text += word
        if word == self.ASR_TEXT_TAG:
            self._text = ""
            word = "\n"
        return word
