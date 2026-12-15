"""ASR / LLM / TTS 插件。导入本包即完成各插件的注册。

插件模块本身不导入 sail、transformers 等依赖，这些依赖在创建实例时才加载，
因此注册表可以在没有设备的机器上使用和测试。
"""

import os
import sys

# 插件模块按顶层模块名引用 base / registry / config / text_utils，需要 python/ 在搜索路径中
_PYTHON_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PYTHON_DIR not in sys.path:
    sys.path.insert(0, _PYTHON_DIR)

from . import asr_qwen3_asr  # noqa: F401
from . import llm_qwen3_5  # noqa: F401
from . import tts_vits_chinese  # noqa: F401
