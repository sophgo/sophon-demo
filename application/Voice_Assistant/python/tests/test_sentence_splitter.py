"""流式切句的单元测试。"""

import unittest

from text_utils import SentenceSplitter


class SentenceSplitterTest(unittest.TestCase):
    def test_period_splits_immediately(self):
        splitter = SentenceSplitter()
        self.assertEqual(splitter.push("你好。"), ["你好。"])
        self.assertEqual(splitter.push("世界"), [])

    def test_multiple_sentences_in_one_delta(self):
        splitter = SentenceSplitter()
        self.assertEqual(splitter.push("你好。世界！好的？"), ["你好。", "世界！", "好的？"])

    def test_comma_waits_for_min_length(self):
        splitter = SentenceSplitter(comma_chars=8)
        self.assertEqual(splitter.push("你好，"), [])
        self.assertEqual(splitter.push("世界。"), ["你好，世界。"])
        self.assertEqual(splitter.push("今天天气很好，我们出去玩吧。"), ["今天天气很好，我们出去玩吧。"])

    def test_comma_splits_when_long_enough(self):
        splitter = SentenceSplitter(comma_chars=8)
        self.assertEqual(splitter.push("今天天气真的很好，"), ["今天天气真的很好，"])

    def test_max_chars_forces_split(self):
        splitter = SentenceSplitter(max_chars=10, comma_chars=8)
        self.assertEqual(splitter.push("一二三四五六七八九十甲乙"), ["一二三四五六七八九十"])
        self.assertEqual(splitter.flush(), ["甲乙"])

    def test_flush_returns_remainder(self):
        splitter = SentenceSplitter()
        splitter.push("没有标点的半句")
        self.assertEqual(splitter.flush(), ["没有标点的半句"])
        self.assertEqual(splitter.flush(), [])

    def test_first_sentence_splits_at_first_comma(self):
        splitter = SentenceSplitter(comma_chars=8, first_comma_chars=2)
        self.assertEqual(splitter.push("你好，世界。"), ["你好，", "世界。"])
        # 第一句之后恢复普通阈值
        self.assertEqual(splitter.push("今天天气很好，"), [])
        self.assertEqual(splitter.push("我们出去玩吧。"), ["今天天气很好，我们出去玩吧。"])

    def test_first_comma_chars_defaults_to_comma_chars(self):
        splitter = SentenceSplitter(comma_chars=8)
        self.assertEqual(splitter.push("确实，"), [])
        self.assertEqual(splitter.first_comma_chars, 8)

    def test_blank_text_produces_nothing(self):
        splitter = SentenceSplitter()
        self.assertEqual(splitter.push("   "), [])
        self.assertEqual(splitter.flush(), [])


if __name__ == "__main__":
    unittest.main()
