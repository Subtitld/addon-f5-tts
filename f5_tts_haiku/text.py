"""F5-TTS's text, as audio.cpp should be handed it.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: MIT

F5-TTS reads text as a list of tokens, the lines of its vocab.txt: single
characters for every script but Chinese, which it reads as pinyin syllables
with their tone ("ni3", "hao3"), each one token. Upstream F5-TTS
(f5_tts/model/utils.py, convert_char_to_pinyin) turns a line into those
tokens with jieba and pypinyin. audio.cpp's F5-TTS takes a token per UTF-8
character and nothing else, so on its own it can read English but not
Chinese, and it reads F5-TTS's vocab.txt wrong besides (the file has
Windows line ends, which audio.cpp keeps as part of each token).

So the add-on gives audio.cpp a vocab.txt of its own, written beside the
checkpoint from the downloaded one (write_vocab): the same tokens on the same
lines, so every token keeps its number, with Unix line ends, and with each
token that is longer than one character (the 1,325 pinyin syllables) spelled
as one character of Unicode's private use area instead. A line is then
turned into tokens as upstream does (tokens), and each token written as its
one character (encode), which audio.cpp looks up one character at a time and
finds on the right line.

audio.cpp estimates how long a line lasts by counting its characters against
the reference's; upstream counts UTF-8 bytes. The two agree on English. For a
line with Chinese, speed_factor gives the `speed` that makes audio.cpp's
estimate upstream's.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

log = logging.getLogger('f5-tts.text')

# The first private-use code point a multi-character token is spelled as.
PRIVATE_USE = 0xE000
_PRIVATE_USE_END = 0xF8FF

# Upstream's own translation table, "to address oov".
_CUSTOM_TRANS = str.maketrans({';': ',', '“': '"', '”': '"', '‘': "'", '’': "'"})


def is_chinese(c: str) -> bool:
    """Upstream's test: the characters it reads as pinyin."""
    return '\u3100' <= c <= '\u9fff'


def has_chinese(text: str) -> bool:
    return any(is_chinese(c) for c in text)


# ---------------------------------------------------------------------------
# The vocabulary
# ---------------------------------------------------------------------------
def read_upstream_vocab(path: Path) -> list[str]:
    """vocab.txt's tokens, in order, as upstream's get_tokenizer reads them
    (a text-mode read, so a line ends at \\n, \\r\\n or \\r)."""
    with open(path, encoding='utf-8') as handle:
        return [line[:-1] if line.endswith('\n') else line for line in handle]


class Vocab:
    """The tokens and how each is spelled in the vocab.txt audio.cpp reads."""

    def __init__(self, tokens: list[str]):
        self.tokens = tokens
        self.spelling: dict[str, str] = {}
        code = PRIVATE_USE
        for token in tokens:
            if len(token) == 1:
                if PRIVATE_USE <= ord(token) <= _PRIVATE_USE_END:
                    raise ValueError(f'vocab.txt holds the private-use character U+{ord(token):04X}')
                self.spelling.setdefault(token, token)
            elif token and token not in self.spelling:
                if code > _PRIVATE_USE_END:
                    raise ValueError('vocab.txt has more long tokens than the private use area has characters')
                self.spelling[token] = chr(code)
                code += 1

    @classmethod
    def load(cls, upstream: Path) -> 'Vocab':
        return cls(read_upstream_vocab(upstream))

    def audiocpp_lines(self) -> list[str]:
        """The vocab.txt audio.cpp reads: line for line, each token as its one character."""
        return [self.spelling.get(token, token) if token else token for token in self.tokens]

    def encode(self, tokens: list[str]) -> str:
        """Tokens as the characters audio.cpp looks up. A token not in the
        vocabulary becomes a space, which is what F5-TTS reads it as
        (an unknown token is number 0, the space)."""
        return ''.join(self.spelling.get(token, ' ') for token in tokens)


def write_vocab(upstream: Path, out: Path) -> None:
    """Write `out`, the vocab.txt audio.cpp reads, from F5-TTS's own `upstream`."""
    lines = Vocab.load(upstream).audiocpp_lines()
    part = out.with_name(out.name + '.part')
    with open(part, 'w', encoding='utf-8', newline='\n') as handle:
        handle.write('\n'.join(lines))
        handle.write('\n')
    part.replace(out)


def vocab_is_current(upstream: Path, out: Path) -> bool:
    try:
        lines = out.read_text(encoding='utf-8').split('\n')
    except OSError:
        return False
    return lines[:-1] == Vocab.load(upstream).audiocpp_lines() and lines[-1] == ''


# ---------------------------------------------------------------------------
# Lines into tokens
# ---------------------------------------------------------------------------
_jieba = None


def _chinese_tools():
    """jieba and pypinyin, imported on the first line with Chinese in it (jieba's dictionary is large)."""
    global _jieba
    from pypinyin import Style, lazy_pinyin
    if _jieba is None:
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', SyntaxWarning)  # jieba 0.42.1's regular expressions, on Python 3.12+
            import jieba
        jieba.setLogLevel(logging.WARNING)
        jieba.initialize()
        _jieba = jieba
    return _jieba, lazy_pinyin, Style


def tokens(text: str) -> list[str]:
    """`text` as F5-TTS's tokens: upstream's convert_char_to_pinyin.

    Upstream runs every line through jieba; a line without Chinese comes out
    of it as its own characters, but for a space jieba puts before a run of
    Latin letters glued to punctuation ("e-mail" reads "e- mail"). That
    makes no difference to how it is spoken, so a line without Chinese is
    taken as it is, without loading jieba's dictionary."""
    text = text.translate(_CUSTOM_TRANS)
    if not has_chinese(text):
        return list(text)
    jieba, lazy_pinyin, Style = _chinese_tools()
    char_list: list[str] = []
    for seg in jieba.cut(text):
        seg_byte_len = len(seg.encode('utf-8'))
        if seg_byte_len == len(seg):  # pure alphabets and symbols
            if char_list and seg_byte_len > 1 and char_list[-1] not in " :'\"":
                char_list.append(' ')
            char_list.extend(seg)
        elif seg_byte_len == 3 * len(seg):  # pure East Asian characters
            seg_ = lazy_pinyin(seg, style=Style.TONE3, tone_sandhi=True)
            for i, c in enumerate(seg):
                if is_chinese(c):
                    char_list.append(' ')
                char_list.append(seg_[i])
        else:  # mixed characters, alphabets and symbols
            for c in seg:
                if ord(c) < 256:
                    char_list.extend(c)
                elif is_chinese(c):
                    char_list.append(' ')
                    char_list.extend(lazy_pinyin(c, style=Style.TONE3, tone_sandhi=True))
                else:
                    char_list.append(c)
    return char_list


def reference_text(text: str) -> str:
    """The reference's transcript ending as upstream ends it (". ", or "。");
    audio.cpp adds the space after an ASCII character itself."""
    text = ' '.join(text.split())
    if text.endswith('。') or text.endswith('.'):
        return text
    return text + '.'


def speed_factor(ref_text: str, ref_encoded: str, line: str, line_encoded: str) -> float:
    """The `speed` that turns audio.cpp's estimate of the line's length
    (characters of the encoded line against the encoded reference) into
    upstream's (UTF-8 bytes of the text as written). 1.0 when they agree."""
    ref_bytes = len(ref_text.encode('utf-8')) + (1 if ref_text[-1:].isascii() else 0)
    ref_chars = len(ref_encoded) + (1 if ref_encoded[-1:].isascii() else 0)
    line_bytes = len(line.encode('utf-8'))
    if not ref_bytes or not ref_chars or not line_bytes or not line_encoded:
        return 1.0
    factor = (len(line_encoded) / ref_chars) / (line_bytes / ref_bytes)
    return min(3.0, max(0.33, factor))


# ---------------------------------------------------------------------------
# Lines into passes
# ---------------------------------------------------------------------------
# A sentence ends at . ! ? … or their full-width forms (maybe with a closing
# quote or bracket after it); Chinese needs no space after its full stop.
_SENTENCE_END = re.compile(r'(?<=[.!?…])\s+|(?<=[.!?…]["”»’)\]])\s+|(?<=[。！？])\s*')
_CLAUSE_END = re.compile(r'(?<=[,;:])\s+|(?<=[，；：、])\s*')


def _split(pattern: re.Pattern, text: str) -> list[str]:
    return [piece.strip() for piece in pattern.split(text) if piece and piece.strip()]


def pieces(text: str, max_chars: int, measure) -> list[str]:
    """`text` in pieces of at most `max_chars` as `measure` counts them,
    whole sentences where they fit, else clauses; a clause longer than that
    is left whole (audio.cpp splits it at a space). Each piece is one pass
    of the model, and a cancel stops between two."""
    text = ' '.join(text.split())
    units: list[str] = []
    for sentence in _split(_SENTENCE_END, text):
        if measure(sentence) <= max_chars:
            units.append(sentence)
        else:
            units.extend(_split(_CLAUSE_END, sentence))
    out: list[str] = []
    for unit in units:
        if out:
            joined = f'{out[-1]} {unit}' if not has_chinese(out[-1][-1:]) and out[-1][-1:] not in '。！？，；：、' \
                else out[-1] + unit
            if measure(joined) <= max_chars or measure(unit) < 12:
                out[-1] = joined
                continue
        out.append(unit)
    return out
