# coding=utf-8
# Copyright 2026 The Qwen team, Alibaba Group and the HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Qwen3-ASR 的前处理代码，取自 qwen_asr 0.0.6（Apache-2.0）。

来源：qwen_asr/core/transformers_backend/ 下的 configuration_qwen3_asr.py 与
processing_qwen3_asr.py，内容未作修改，许可证见同目录 LICENSE。

不直接安装 qwen_asr 包的原因：该包把 transformers 精确锁定为 4.57.6，并且其
PyTorch 模型代码无法在 transformers 5.7.0 下导入；bmodel 推理只需要这里的
前处理部分（音频特征提取 + 分词 + 音频占位 token 展开）。
"""

from .configuration_qwen3_asr import Qwen3ASRConfig
from .processing_qwen3_asr import Qwen3ASRProcessor

__all__ = ["Qwen3ASRConfig", "Qwen3ASRProcessor"]
