import numpy as np

from ._sample import add_sample_python
from registry import register
from base import LLM


@register("llm", "qwen3_5")
class Qwen35(LLM):
    """Qwen3.5 大语言模型，推理代码来自 sample/Qwen3_5/python/qwen3_5.py。

    generate() 的解码过程与 sample/Qwen3_5/python/webui.py 的 stream_round 文本分支一致。
    """

    defaults = {"log_level": "INFO"}

    def __init__(self, opts, dev_id):
        super().__init__(opts, dev_id)
        import argparse
        add_sample_python("Qwen3_5")
        from qwen3_5 import Qwen3_5

        args = argparse.Namespace(model_path=opts["model"], config_path=opts["config"],
                                  devid=dev_id, video_ratio=0.25,
                                  log_level=opts.get("log_level", "INFO"), do_sample=False)
        self.engine = Qwen3_5(args)
        # 不支持多轮历史的 bmodel 每轮都要回放完整对话，这里保存已经完成的轮次
        self.history = []

    def reset(self):
        self.history = []
        self.engine.clear_history()
        self.engine.history_max_posid = 0

    def generate(self, text):
        engine = self.engine
        messages = self._build_messages(text)
        inputs = engine.process(messages, "text")
        token_len = inputs.input_ids.numel()
        max_input_tokens = (engine.seq_len - 1 if engine.support_history
                            else engine.MAX_INPUT_LENGTH)
        if token_len > max_input_tokens:
            raise ValueError(
                f"输入过长：{token_len} 个 token，模型上限 {max_input_tokens}，"
                f"可用 reset() 清空对话历史后重试")
        if engine.support_history and ((token_len + engine.history_length > engine.seq_len - 128)
                                       or (engine.history_length > engine.PREFILL_KV_LENGTH)):
            engine.clear_history()
            engine.history_max_posid = 0
            self.history = []
            # 历史清空后相当于新对话，重新带上系统提示词
            messages = self._build_messages(text)
            inputs = engine.process(messages, "text")
            token_len = inputs.input_ids.numel()

        engine.forward_embed(inputs.input_ids.numpy())
        engine.max_posid = token_len - 1
        position_ids = np.array(3 * [i for i in range(token_len)], dtype=np.int32)
        token = engine.forward_prefill(position_ids)

        pending = []
        answer = ""
        max_new_tokens = self.opts.get("max_new_tokens")
        generated = 0
        while token not in [engine.ID_IM_END, engine.ID_END] and engine.history_length < engine.seq_len:
            if max_new_tokens is not None and generated >= max_new_tokens:
                break
            generated += 1
            pending.append(token)
            word = engine.tokenizer.decode(pending, skip_special_tokens=True)
            if "�" not in word:
                if len(pending) == 1:
                    pre_word = word
                    word = engine.tokenizer.decode([token, token], skip_special_tokens=True)[len(pre_word):]
                pending = []
                if word:
                    answer += word
                    yield word
            engine.max_posid += 1
            position_ids = np.array([engine.max_posid] * 3, dtype=np.int32)
            token = engine.forward_next(position_ids)
        engine.history_max_posid = engine.max_posid + 2
        self.history.append((text, answer))

    def _build_messages(self, text):
        engine = self.engine
        messages = []
        # history 版 bmodel 在 KV 里保留了之前轮次（含第一轮的系统提示词），
        # 只有首轮需要带上系统提示词；非 history 版每轮都要把完整对话拼回 prompt。
        if not engine.support_history or engine.history_length == 0:
            messages.append({"role": "system", "content": self.opts.get("system_prompt", "")})
        if not engine.support_history:
            for question, answer in self.history:
                messages.append(self._user_message(question))
                messages.append({"role": "assistant", "content": answer})
        messages.append(self._user_message(text))
        return messages

    @staticmethod
    def _user_message(text):
        return {"role": "user", "content": [{"type": "text", "text": text}]}

    def close(self):
        self.engine = None
