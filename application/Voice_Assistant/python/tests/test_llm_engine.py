"""Qwen3.5 插件的多轮消息构造单元测试（不加载模型）。"""

import unittest

from engines.llm_qwen3_5 import Qwen35


class FakeEngine:
    def __init__(self, support_history, history_length=0):
        self.support_history = support_history
        self.history_length = history_length


class Qwen35MessagesTest(unittest.TestCase):
    def make_llm(self, support_history, history_length=0):
        llm = object.__new__(Qwen35)
        llm.opts = {"system_prompt": "系统提示"}
        llm.engine = FakeEngine(support_history, history_length)
        llm.history = [("上一轮问题", "上一轮回答")]
        return llm

    def test_non_history_replays_full_conversation(self):
        llm = self.make_llm(False)
        messages = llm._build_messages("这一轮问题")
        self.assertEqual(messages[0], {"role": "system", "content": "系统提示"})
        self.assertEqual(messages[1]["content"][0]["text"], "上一轮问题")
        self.assertEqual(messages[2]["role"], "assistant")
        self.assertEqual(messages[3]["content"][0]["text"], "这一轮问题")
        self.assertEqual(len(messages), 4)

    def test_history_first_round_includes_system_prompt(self):
        llm = self.make_llm(True, history_length=0)
        messages = llm._build_messages("第一轮问题")
        self.assertEqual([m["role"] for m in messages], ["system", "user"])

    def test_history_later_round_only_sends_new_question(self):
        llm = self.make_llm(True, history_length=128)
        messages = llm._build_messages("这一轮问题")
        self.assertEqual([m["role"] for m in messages], ["user"])
        self.assertEqual(messages[0]["content"][0]["text"], "这一轮问题")


if __name__ == "__main__":
    unittest.main()
