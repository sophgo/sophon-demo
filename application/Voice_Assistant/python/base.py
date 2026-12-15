"""ASR / LLM / TTS 三个阶段的统一接口。"""


class ASR:
    """语音识别：把一段音频转成文字。"""

    # 可被配置覆盖的默认选项
    defaults = {}

    def __init__(self, opts, dev_id):
        self.opts = opts
        self.dev_id = dev_id

    def close(self):
        """释放模型占用的设备资源。程序退出前调用。"""

    def transcribe(self, audio_path, language=None):
        """返回识别出的文字。language 为 None 时由模型自动判断语言。"""
        raise NotImplementedError


class LLM:
    """大语言模型：根据用户输入生成回答。"""

    defaults = {}

    def __init__(self, opts, dev_id):
        self.opts = opts
        self.dev_id = dev_id

    def generate(self, text):
        """逐段返回回答的文字（生成器），内部维护多轮对话历史。"""
        raise NotImplementedError

    def reset(self):
        """清空对话历史。"""

    def close(self):
        """释放模型占用的设备资源。程序退出前调用。"""


class TTS:
    """语音合成：把文字转成音频。"""

    defaults = {}

    def __init__(self, opts, dev_id):
        self.opts = opts
        self.dev_id = dev_id

    def close(self):
        """释放模型占用的设备资源。程序退出前调用。"""

    def synthesize(self, text):
        """返回 (float32 单声道音频数组, 采样率)。"""
        raise NotImplementedError
