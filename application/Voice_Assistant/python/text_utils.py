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
