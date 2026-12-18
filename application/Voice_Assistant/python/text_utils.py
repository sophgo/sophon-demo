"""送给语音合成的文字处理。"""

# Markdown 符号和装饰性字符，朗读时没有意义
_STRIP_CHARS = set("*#`~_>|\\[]{}")

# 表情符号与杂项图形符号的码位范围
_SYMBOL_RANGES = ((0x2600, 0x27BF), (0x1F000, 0x1FAFF))


def _is_symbol(char):
    code = ord(char)
    return char in _STRIP_CHARS or code == 0xFE0F or \
        any(low <= code <= high for low, high in _SYMBOL_RANGES)


def clean_for_tts(text):
    """去掉文字中的 Markdown 符号和表情，保留正常的文字与标点。"""
    cleaned = "".join(char for char in text if not _is_symbol(char))
    return cleaned.strip()


def split_by_punctuation(text, max_length):
    """在标点处把文字分段，每段不超过 max_length 个字符。

    规则与 sample/VITS_CHINESE 的 Python 例程一致：从 max_length 处向左找最近的标点切分，
    找不到就直接在 max_length 处切分。
    """
    punctuation = "。！？，、；：,."
    pieces = []
    while len(text) > max_length:
        split_pos = max_length
        while split_pos > 0 and text[split_pos] not in punctuation:
            split_pos -= 1
        if split_pos == 0:
            split_pos = max_length
        pieces.append(text[:split_pos + 1])
        text = text[split_pos + 1:].lstrip()
    pieces.append(text)
    return pieces


# 句末标点：遇到立即切句
_SENTENCE_END = "。！？；.!?;"
# 句中停顿标点：累积到一定长度才切
_CLAUSE_END = "，,、：:"


class SentenceSplitter:
    """流式切句：语言模型逐段输出文字时，把已经完整的句子尽快切出来送去合成。

    max_chars：一段文字超过该长度仍没有标点时强制切分。
    comma_chars：遇到逗号等停顿标点时，已累积的文字达到该长度才切分。
    first_comma_chars：第一句的停顿标点切分阈值；比 comma_chars 小可以更早
        切出第一句，让首句语音提前开始合成。为 None 时与 comma_chars 相同。
    """

    def __init__(self, max_chars=60, comma_chars=8, first_comma_chars=None):
        self.max_chars = max_chars
        self.comma_chars = comma_chars
        self.first_comma_chars = comma_chars if first_comma_chars is None else first_comma_chars
        self._buffer = ""
        self._emitted = False

    def push(self, delta):
        """送入一段新文字，返回本次可以送去合成的完整句子列表。"""
        self._buffer += delta
        sentences = []
        while True:
            cut = self._find_cut()
            if cut is None:
                break
            sentence = self._buffer[:cut].strip()
            self._buffer = self._buffer[cut:].lstrip()
            if sentence:
                sentences.append(sentence)
                self._emitted = True
        if len(self._buffer) >= self.max_chars:
            sentence = self._buffer[:self.max_chars].strip()
            self._buffer = self._buffer[self.max_chars:]
            if sentence:
                sentences.append(sentence)
                self._emitted = True
        return sentences

    def flush(self):
        """回答结束时取出剩下的文字。"""
        sentence = self._buffer.strip()
        self._buffer = ""
        return [sentence] if sentence else []

    def _find_cut(self):
        comma_chars = self.comma_chars if self._emitted else self.first_comma_chars
        for index, char in enumerate(self._buffer):
            if char in _SENTENCE_END or char == "\n":
                return index + 1
            if char in _CLAUSE_END and index + 1 >= comma_chars:
                return index + 1
        return None
