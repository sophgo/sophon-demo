# ==============================================================================
# Copyright (C) 2025 Sophgo Technologies Inc.  All rights reserved.
#
# TPU-MLIR is licensed under the 2-Clause BSD License except for the
# third-party components.
#
# ==============================================================================

"""Qwen3-ASR 语音识别例程（sophon-sail Python 推理）。

推理部分对应 LLM-TPU 上游 models/Qwen3_ASR/python_demo/chat.cpp，
前处理与解码对应上游 pipeline.py，两者合并为一个只依赖 sophon-sail 的 Python 文件。
"""

import argparse
import logging
import sys
import time

import numpy as np
from sophon import sail
from transformers import AutoProcessor

from qwen_asr_processor import Qwen3ASRConfig, Qwen3ASRProcessor
from asr_utils import (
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


def type_convert(sail_dtype):
    if sail_dtype == sail.Dtype.BM_FLOAT32:
        return np.float32
    if sail_dtype == sail.Dtype.BM_FLOAT16:
        return np.float16
    if sail_dtype == sail.Dtype.BM_INT32:
        return np.int32
    if sail_dtype == sail.Dtype.BM_BFLOAT16:
        return np.uint16

    raise TypeError("only support float32/float16/int32/bfloat16 right now")


def register_processor():
    """把 Qwen3-ASR 的前处理类注册到 transformers，之后可用 AutoProcessor 加载。"""
    AutoProcessor.register(Qwen3ASRConfig, Qwen3ASRProcessor, exist_ok=True)


class Qwen3_ASR():

    def __init__(self, args):
        self.version = "1.0.0"
        self.logger = logging.getLogger("Qwen3_ASR")
        logging.basicConfig(level=args.log_level)
        self.logger.info(f"loading model {args.model_path} to dev:{args.devid}")
        st = time.time()

        self.dev_id = args.devid
        self.language = args.language
        self.sample_rate = 16000

        self.handle = sail.Handle(self.dev_id)
        self.net = sail.EngineLLM(args.model_path, sail.BmrtFlag.BM_RUNTIME_SHARE_MEM, [self.dev_id])
        self.logger.info(f"load model cost: {time.time() - st}")

        # ---- 网络发现（对应 chat.cpp 的 init_by_names）----
        self.graph_names = self.net.get_graph_names()
        self.name_embed = "embedding"
        self.name_embed_cache = "embedding_cache"
        self.name_audio = "audio"
        self.name_lm = "lm_head"
        self.name_greedy = "greedy_head"

        self.num_layers = 0
        while "block_" + str(self.num_layers) in self.graph_names:
            self.num_layers += 1
        self.name_blocks = ["block_" + str(i) for i in range(self.num_layers)]
        self.name_blocks_cache = ["block_cache_" + str(i) for i in range(self.num_layers)]
        for name in [self.name_embed, self.name_embed_cache, self.name_audio, self.name_lm] \
                + self.name_blocks_cache:
            if name not in self.graph_names:
                raise RuntimeError(f"bmodel 中找不到网络 {name}")

        self.is_dynamic = self.net.get_is_dynamic("block_0")
        # prefill 的 block 带 past-KV 输入（5 个输入）时才支持多轮历史
        self.support_history = self.net.get_input_num("block_0") == 5
        # prefill 的 block 是否带显式注意力掩码
        self.prefill_mask = self.net.get_input_num("block_0") > 2
        # lm_head 输出为单个 token（[1,1]）时直接取用，否则输出完整 logits
        self.lmhead_with_topk = self.net.get_output_shape(self.name_lm, 0)[1] == 1
        if not self.lmhead_with_topk and self.name_greedy not in self.graph_names:
            raise RuntimeError(
                "bmodel 的 lm_head 输出完整 logits，但其中没有 greedy_head 网络，无法选取 token")

        self.MAX_INPUT_LENGTH = self.net.get_input_shape(self.name_embed, 0)[1]
        self.HIDDEN_SIZE = self.net.get_input_shape(self.name_lm, 0)[1]
        self.SEQLEN = self.net.get_input_shape("block_cache_0", 3)[1]
        self.AUDIO_LENGTH = self.net.get_input_shape(self.name_audio, 0)[3]

        # ---- 张量初始化 ----
        self.input_tensors = {}
        self.output_tensors = {}
        self.past_kv_stride = [1] * len(self.net.get_input_shape("block_cache_0", 3))
        for dim_i in range(len(self.net.get_input_shape("block_cache_0", 3)) - 2, -1, -1):
            self.past_kv_stride[dim_i] = self.net.get_input_shape("block_cache_0", 3)[dim_i + 1] * \
                                            self.past_kv_stride[dim_i + 1]
        self.fa_kv_shape = list(self.net.get_input_shape("block_cache_0", 3))

        embed_output_dtype = self.net.get_output_dtype(self.name_embed_cache, 0)
        self.embed_dtype = embed_output_dtype
        if embed_output_dtype == sail.Dtype.BM_FLOAT16:
            self.MASK_VALUE = 0xF0E2
        elif embed_output_dtype == sail.Dtype.BM_BFLOAT16:
            self.MASK_VALUE = 0xC61C
        else:
            self.logger.error(f"Unsupported dtype for mask: {embed_output_dtype}")
            raise TypeError("Only support float16/bfloat16 for attention mask")

        self.input_tensors[self.name_embed] = self.net.create_max_input_tensors(self.name_embed)
        self.output_tensors[self.name_embed] = self.net.create_max_output_tensors(self.name_embed)
        self.input_tensors[self.name_embed_cache] = self.net.create_max_input_tensors(self.name_embed_cache)
        self.output_tensors[self.name_embed_cache] = self.net.create_max_output_tensors(self.name_embed_cache)
        self.input_tensors[self.name_audio] = self.net.create_max_input_tensors(self.name_audio)
        self.output_tensors[self.name_audio] = self.net.create_max_output_tensors(self.name_audio)
        self.input_tensors[self.name_lm] = self.net.create_max_input_tensors(self.name_lm)
        self.output_tensors[self.name_lm] = self.net.create_max_output_tensors(self.name_lm)
        if not self.lmhead_with_topk:
            self.input_tensors[self.name_greedy] = self.net.create_max_input_tensors(self.name_greedy)
            self.output_tensors[self.name_greedy] = self.net.create_max_output_tensors(self.name_greedy)

        # 隐藏状态缓冲区：词嵌入输出和音频编码输出拼接于此，供各 block 读取
        self.dev_buffer = sail.Tensor(self.handle, [1, self.MAX_INPUT_LENGTH, self.HIDDEN_SIZE],
                                      self.embed_dtype, False, True)

        self.input_tensors[self.name_blocks[0]] = self.net.create_max_input_tensors(self.name_blocks[0])

        # 每层独立的输出张量，避免相邻层共用一块显存时读写冲突（与 C++ 每层使用自己的 output_mems 一致）
        self.prefill_hidden_outputs = []
        self.decode_hidden_outputs = []
        for _ in range(self.num_layers):
            self.prefill_hidden_outputs.append(
                sail.Tensor(self.handle, [1, self.MAX_INPUT_LENGTH, self.HIDDEN_SIZE],
                            self.embed_dtype, False, True))
            self.decode_hidden_outputs.append(
                sail.Tensor(self.handle, [1, 1, self.HIDDEN_SIZE],
                            self.embed_dtype, False, True))

        # decode 阶段的位置编码与注意力掩码（各层共用）
        self.next_pos_ids_input = self.init_sail_tensor(self.name_blocks_cache[0], 1)
        self.next_attention_mask_input = self.init_sail_tensor(self.name_blocks_cache[0], 2)

        # past-KV：绑定 bmodel 内部显存，与 C++ 使用 input_mems 的做法一致
        self.past_key_input = []
        self.past_value_input = []
        for i in range(self.num_layers):
            self.input_tensors[self.name_blocks_cache[i]] = self.net.get_input_tensors(self.name_blocks_cache[i])
            self.past_key_input.append(self.input_tensors[self.name_blocks_cache[i]][3])
            self.past_value_input.append(self.input_tensors[self.name_blocks_cache[i]][4])

        # ---- 前处理与分词器 ----
        register_processor()
        self.processor = AutoProcessor.from_pretrained(args.config_path, fix_mistral_regex=True)
        self.tokenizer = self.processor.tokenizer
        self.ID_IM_END = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        self.ID_AUDIO_BOS = self.tokenizer.convert_tokens_to_ids(self.processor.audio_bos_token)

        self.max_posid = 0
        self.clear_history()
        self.logger.info(f"Num Layers: {self.num_layers}, MAX_INPUT_LENGTH: {self.MAX_INPUT_LENGTH}, "
                         f"SEQLEN: {self.SEQLEN}, AUDIO_LENGTH: {self.AUDIO_LENGTH}, "
                         f"dynamic: {self.is_dynamic}, history: {self.support_history}, "
                         f"lmhead_with_topk: {self.lmhead_with_topk}")
        self.logger.info(f"init cost: {time.time() - st}")

    def init_sail_tensor(self, name, tensor_idx, shape=None, is_input=True):
        if is_input:
            return sail.Tensor(self.handle,
                               self.net.get_input_shape(name, tensor_idx) if shape is None else shape,
                               self.net.get_input_dtype(name, tensor_idx), False, True)
        return sail.Tensor(self.handle,
                           self.net.get_output_shape(name, tensor_idx) if shape is None else shape,
                           self.net.get_output_dtype(name, tensor_idx), False, True)

    @staticmethod
    def update_declared(tensor, data):
        """按 data 的形状写入数据，再恢复张量原来声明的形状。

        部分张量声明的形状与实际数据行数不一致（例如位置编码声明为 [1, L]，实际存放 3 行），
        启动网络时必须使用声明的形状，与 chat.cpp 的做法一致。
        """
        shape = tensor.shape()
        tensor.reshape(list(data.shape))
        tensor.update_data(data)
        tensor.reshape(shape)

    def clear_history(self):
        """重置运行状态并把 KV 缓存清零（对应 chat.cpp 的 init 与 clear_history）。"""
        self.token_length = 0
        self.history_length = 0
        self.max_posid = 0
        # 未清零的显存里可能留有上一次运行的异常值；注意力计算中被屏蔽的位置仍会被读取，
        # 一旦读到 NaN/Inf，结果就会被带坏，所以每次开始新的识别前都清零
        for i in range(self.num_layers):
            self.past_key_input[i].zeros()
            self.past_value_input[i].zeros()

    # ------------------------------------------------------------------
    # 推理四步（对应 chat.cpp 的 forward_embed / forward_audio /
    # forward_first / forward_next）
    # ------------------------------------------------------------------
    def forward_embed(self, tokens):
        """词嵌入，结果写入隐藏状态缓冲区开头。tokens 为一维 token id 数组。"""
        self.token_length = len(tokens)
        input_ids = np.zeros((1, self.MAX_INPUT_LENGTH),
                             dtype=type_convert(self.input_tensors[self.name_embed][0].dtype()))
        input_ids[0, :self.token_length] = tokens
        self.input_tensors[self.name_embed][0].update_data(input_ids)
        self.net.process(self.name_embed, self.input_tensors[self.name_embed],
                         self.output_tensors[self.name_embed])
        self.dev_buffer.sync_d2d(self.output_tensors[self.name_embed][0], 0, 0,
                                 self.MAX_INPUT_LENGTH * self.HIDDEN_SIZE)

    def forward_audio(self, input_features, feature_attention_mask, input_ids):
        """音频编码，每块输出的 13 个 token 写入缓冲区中对应的音频占位位置。"""
        chunks = chunk_audio_features(input_features, feature_attention_mask, self.AUDIO_LENGTH)
        check_audio_slots(input_ids, chunks.shape[0], self.ID_AUDIO_BOS)
        offsets = audio_offsets(input_ids, chunks.shape[0], self.ID_AUDIO_BOS)
        audio_shape = self.input_tensors[self.name_audio][0].shape()
        audio_out = self.output_tensors[self.name_audio][0]
        for i in range(chunks.shape[0]):
            chunk = chunks[i].astype(np.float32, copy=False).reshape(audio_shape)
            self.input_tensors[self.name_audio][0].update_data(chunk)
            self.net.process(self.name_audio, self.input_tensors[self.name_audio],
                             self.output_tensors[self.name_audio])
            self.dev_buffer.sync_d2d(audio_out, 0, int(offsets[i]) * self.HIDDEN_SIZE,
                                     audio_out.size())

    def forward_first(self, position_ids):
        """prefill：所有 token 过一遍各 block，再取最后一个位置做 lm_head 得到首个 token。"""
        if self.prefill_mask:
            attention_mask = prefill_attention_mask(
                self.token_length, self.MAX_INPUT_LENGTH, self.is_dynamic, self.MASK_VALUE,
                type_convert(self.input_tensors[self.name_blocks[0]][2].dtype()))
        pos_dtype = type_convert(self.input_tensors[self.name_blocks[0]][1].dtype())
        position_ids_pad = pad_position_ids(position_ids, self.MAX_INPUT_LENGTH, self.is_dynamic, pos_dtype)

        block_inputs = self.input_tensors[self.name_blocks[0]]
        if self.is_dynamic:
            block_inputs[1].reshape([3, self.token_length])
            block_inputs[1].update_data(position_ids_pad)
            if self.prefill_mask:
                block_inputs[2].reshape([1, 1, self.token_length, self.token_length])
        else:
            # 静态模型的位置编码张量按 [1, MAX] 报告，但显存里实际存放 3 行：
            # 先按 [3, MAX] 写入数据，再恢复成网络声明的形状去启动（与 chat.cpp 一致）
            pos_shape = block_inputs[1].shape()
            block_inputs[1].reshape([3, self.MAX_INPUT_LENGTH])
            block_inputs[1].update_data(position_ids_pad)
            block_inputs[1].reshape(pos_shape)
        if self.prefill_mask:
            block_inputs[2].update_data(attention_mask.reshape(block_inputs[2].shape()))

        out_mem = self.dev_buffer
        for idx in range(self.num_layers):
            if self.is_dynamic:
                block_inputs[0] = sail.Tensor(out_mem, [1, self.token_length, self.HIDDEN_SIZE], 0)
            else:
                block_inputs[0] = out_mem
            block_outputs = {0: self.prefill_hidden_outputs[idx],
                             1: self.past_key_input[idx],
                             2: self.past_value_input[idx]}
            self.net.process(self.name_blocks[idx], block_inputs, block_outputs)
            out_mem = self.prefill_hidden_outputs[idx]

        lm_input = sail.Tensor(out_mem, [1, self.HIDDEN_SIZE],
                               (self.token_length - 1) * self.HIDDEN_SIZE)
        token = self.lm_head(lm_input)
        self.token_length += 1
        self.history_length = self.token_length
        return token

    def forward_next(self, position_ids):
        """decode：上一个 token 经词嵌入后过各 block，得到下一个 token。"""
        attention_mask = decode_attention_mask(self.history_length, self.SEQLEN, self.MASK_VALUE,
                                               type_convert(self.next_attention_mask_input.dtype()))
        self.update_declared(self.next_pos_ids_input, np.array(position_ids, dtype=np.int32).reshape(3, 1))
        self.next_attention_mask_input.update_data(attention_mask.reshape(self.next_attention_mask_input.shape()))

        self.input_tensors[self.name_embed_cache][0].update_data(
            np.array([self.last_id], dtype=type_convert(
                self.input_tensors[self.name_embed_cache][0].dtype())).reshape(
                    self.input_tensors[self.name_embed_cache][0].shape()))
        self.net.process(self.name_embed_cache, self.input_tensors[self.name_embed_cache],
                         self.output_tensors[self.name_embed_cache])

        out_mem = self.output_tensors[self.name_embed_cache][0]
        cur_pos = self.history_length - 1
        fa_view_shape = [1, 1] + self.fa_kv_shape[2:]
        token_offset = cur_pos * self.past_kv_stride[1]
        for idx in range(self.num_layers):
            new_k_view = sail.Tensor(self.past_key_input[idx], fa_view_shape, token_offset)
            new_v_view = sail.Tensor(self.past_value_input[idx], fa_view_shape, token_offset)
            block_inputs = {0: out_mem,
                            1: self.next_pos_ids_input,
                            2: self.next_attention_mask_input,
                            3: self.past_key_input[idx],
                            4: self.past_value_input[idx]}
            block_outputs = {0: self.decode_hidden_outputs[idx],
                             1: new_k_view,
                             2: new_v_view}
            self.net.process(self.name_blocks_cache[idx], block_inputs, block_outputs)
            out_mem = self.decode_hidden_outputs[idx]

        token = self.lm_head(out_mem)
        self.token_length += 1
        self.history_length += 1
        return token

    def lm_head(self, hidden):
        """hidden 过 lm_head；输出不是单个 token 时再经 greedy_head 取 token。"""
        self.net.process(self.name_lm, {0: hidden}, self.output_tensors[self.name_lm])
        if self.lmhead_with_topk:
            token = int(self.output_tensors[self.name_lm][0].asnumpy().item())
        else:
            self.input_tensors[self.name_greedy][0] = self.output_tensors[self.name_lm][0]
            self.net.process(self.name_greedy, self.input_tensors[self.name_greedy],
                             self.output_tensors[self.name_greedy])
            token = int(self.output_tensors[self.name_greedy][0].asnumpy())
        self.last_id = token
        return token

    # ------------------------------------------------------------------
    # 对外接口
    # ------------------------------------------------------------------
    def transcribe(self, audio_path, context="", language=None, verbose=True):
        """识别一段音频，返回识别文本。

        audio_path: 16 kHz 单声道 wav 或任意 librosa 可读取的音频（自动重采样）。
        context:     system 提示内容，例如说话背景，可留空。
        language:    强制识别语言（如 "Chinese"），None 时使用启动参数或由模型自动判断。
        verbose:     是否在终端逐段打印识别文本。
        """
        language = self.language if language is None else language
        # 每次识别都是独立的一次：清空上一段音频留下的 KV 缓存和计数
        self.clear_history()
        text = build_prompt(self.processor, context, language)
        audio = load_audio(audio_path, self.sample_rate)
        inputs = self.processor(text=text, audio=[audio], return_tensors="pt", padding=True)

        input_ids = inputs.input_ids.squeeze(0).numpy()
        check_input_length(len(input_ids), self.MAX_INPUT_LENGTH)

        position_ids = rope_position_ids(inputs.attention_mask.numpy())
        self.max_posid = int(position_ids.max())

        first_start = time.time()
        self.forward_embed(input_ids)
        self.forward_audio(inputs.input_features.numpy(),
                           inputs.feature_attention_mask.numpy(), input_ids)
        token = self.forward_first(position_ids)
        first_end = time.time()

        decoder = TextDecoder(self.tokenizer)
        tok_num = 0
        while token != self.ID_IM_END and self.history_length < self.SEQLEN:
            word = decoder.push(token)
            if verbose and word is not None:
                print(word, flush=True, end="")
            tok_num += 1
            self.max_posid += 1
            token = self.forward_next([self.max_posid] * 3)
        next_end = time.time()
        if verbose:
            first_duration = first_end - first_start
            next_duration = next_end - first_end
            tps = tok_num / next_duration if next_duration > 0 else 0.0
            print(f"\nFTL: {first_duration:.3f} s")
            print(f"TPS: {tps:.3f} token/s")
        return decoder.text

    def interactive(self):
        """交互模式，与上游一致：输入 @<音频路径> 进行识别。"""
        print("""\n=================================================================
1. If you want to quit, please enter one of [/q, /quit, /exit]
2. To create a new asr session, please enter one of [/clear, /new]
3. To transcribe audio, include @<audio path> in your input
=================================================================""")
        while True:
            try:
                input_str = input("\nContext: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nExit.")
                break
            if input_str in ["/exit", "/q", "/quit"]:
                break
            if input_str in ["/clear", "/new", "/c"]:
                print("New asr session created.")
                self.clear_history()
                continue

            tokens = input_str.split()
            media_paths = [t[1:] for t in tokens if t.startswith("@") and len(t) > 1]
            context = " ".join(t for t in tokens if not (t.startswith("@") and len(t) > 1))
            if not media_paths:
                print("Error: No audio, try again!! (example: @../datasets/asr_zh.wav)")
                continue
            if len(media_paths) > 1:
                print("Only one audio file is supported, using: {}".format(media_paths[0]))
            try:
                self.transcribe(media_paths[0], context=context)
            except (AudioTooLongError, FileNotFoundError, ValueError) as e:
                print(f"\nError: {e}")
                self.clear_history()


def main(args):
    model = Qwen3_ASR(args)
    if args.audio:
        model.transcribe(args.audio, context=args.context)
    else:
        model.interactive()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # yapf: disable
    parser.add_argument('-m', '--model_path', type=str, required=True,
                        help='path to the bmodel file')
    parser.add_argument('-c', '--config_path', type=str, default="config",
                        help='path to the processor config')
    parser.add_argument('-d', '--devid', type=int, default=0, help='device ID to use')
    parser.add_argument('-l', '--language', type=str, default=None,
                        help='force language, e.g. Chinese / English')
    parser.add_argument('-a', '--audio', type=str, default=None,
                        help='audio file to transcribe; omit for interactive mode')
    parser.add_argument('--context', type=str, default="",
                        help='system context for the recognition')
    parser.add_argument('-ll',
                        '--log_level',
                        type=str,
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                        default="INFO",
                        help='log level, default: INFO, option[DEBUG, INFO, WARNING, ERROR]')
    # yapf: enable
    args = parser.parse_args()
    try:
        main(args)
    except (AudioTooLongError, FileNotFoundError, ValueError) as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
