"""Text as audio.cpp is handed it: the vocabulary it reads, tokens, the reference and the passes.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import numpy as np
import pytest

from conftest import TEST_TOKENS, write_clip, write_vocab
from f5_tts_haiku import engine, spec, text


def test_the_vocab_audiocpp_reads_keeps_every_token_on_its_line(tmp_path):
    upstream = write_vocab(tmp_path / 'vocab.upstream.txt')
    out = tmp_path / 'vocab.txt'
    text.write_vocab(upstream, out)
    raw = out.read_bytes()
    assert b'\r' not in raw
    lines = raw.decode('utf-8').split('\n')
    assert lines[-1] == '' and len(lines) - 1 == len(TEST_TOKENS)
    vocab = text.Vocab(TEST_TOKENS)
    for number, token in enumerate(TEST_TOKENS):
        assert len(lines[number]) == 1, token
        if len(token) == 1:
            assert lines[number] == token
        else:
            assert lines[number] == vocab.spelling[token]
            assert 0xE000 <= ord(lines[number]) <= 0xF8FF
    assert len({line for line in lines[:-1]}) == len(TEST_TOKENS)
    assert text.vocab_is_current(upstream, out)
    out.write_text('stale\n', encoding='utf-8')
    assert not text.vocab_is_current(upstream, out)


def test_the_upstream_vocab_is_read_as_upstream_reads_it(tmp_path):
    """Text mode: \\r\\n ends a line, and the space on line 0 is a token."""
    upstream = write_vocab(tmp_path / 'v.txt')
    assert text.read_upstream_vocab(upstream) == TEST_TOKENS
    (tmp_path / 'lf.txt').write_text(''.join(f'{t}\n' for t in TEST_TOKENS), encoding='utf-8')
    assert text.read_upstream_vocab(tmp_path / 'lf.txt') == TEST_TOKENS


def test_a_private_use_character_in_the_vocab_is_refused():
    with pytest.raises(ValueError):
        text.Vocab([' ', 'a', '\ue000'])


def test_unknown_tokens_are_spaces():
    vocab = text.Vocab(TEST_TOKENS)
    assert vocab.encode(['a', 'ni3', 'zzz9', '😀', 'b']) == f'a{vocab.spelling["ni3"]}  b'


def test_english_is_taken_as_it_is_but_for_upstreams_own_substitutions():
    assert text.tokens('Hello, “world”; it’s me.') == list('Hello, "world", it\'s me.')


def test_chinese_becomes_pinyin_as_upstream_makes_it():
    pytest.importorskip('jieba')
    pytest.importorskip('pypinyin')
    # Upstream's convert_char_to_pinyin, as F5-TTS 1.2.0 gives it for these.
    assert text.tokens('人人生而自由，在尊严和权利上一律平等。') == [
        ' ', 'ren2', ' ', 'ren2', ' ', 'sheng1', ' ', 'er2', ' ', 'zi4', ' ', 'you2', '，',
        ' ', 'zai4', ' ', 'zun1', ' ', 'yan2', ' ', 'he2', ' ', 'quan2', ' ', 'li4', ' ', 'shang4',
        ' ', 'yi1', ' ', 'lv4', ' ', 'ping2', ' ', 'deng3', '。']
    # Tone sandhi, and Latin letters and digits among the characters.
    assert text.tokens('你好') == [' ', 'ni2', ' ', 'hao3']
    assert text.tokens('我用AI模型') == [' ', 'wo3', ' ', 'yong4', ' ', 'A', 'I', ' ', 'mo2', ' ', 'xing2']


def test_the_transcript_ends_as_upstream_ends_it():
    assert text.reference_text('  Hello   there ') == 'Hello there.'
    assert text.reference_text('Hello there.') == 'Hello there.'
    assert text.reference_text('Hello there!') == 'Hello there!.'
    assert text.reference_text('你好。') == '你好。'


def test_the_speed_makes_audiocpps_estimate_upstreams():
    vocab = text.Vocab(TEST_TOKENS)
    ref = 'A reference in English.'
    ref_enc = vocab.encode(text.tokens(ref))
    line = 'Another line, in English.'
    assert text.speed_factor(ref, ref_enc, line, vocab.encode(text.tokens(line))) == 1.0
    # Chinese: 3 bytes a character upstream, ' ' + a syllable (2 characters) here.
    assert text.speed_factor(ref, ref_enc, '中文', ' \ue000 \ue001') == pytest.approx(4 / 6)


def test_pieces_are_whole_sentences_where_they_fit():
    line = 'One short sentence. Another one here! And a third? Yes.'
    assert text.pieces(line, 1000, len) == [line]
    assert text.pieces(line, 40, len) == ['One short sentence. Another one here!', 'And a third? Yes.']
    long = 'This sentence has a clause, and another clause, and a third one that goes on.'
    assert text.pieces(long, 30, len) == ['This sentence has a clause,', 'and another clause,',
                                          'and a third one that goes on.']
    first, second = '这是第一个比较长的句子。', '这是第二个比较长的句子！'
    assert text.pieces(first + second, 13, len) == [first, second]
    # A piece too short to stand alone joins the one before it.
    assert text.pieces(first + '好的。', 13, len) == [first + '好的。']
    assert text.pieces('  \n ', 10, len) == []


def test_the_reference_is_prepared_as_upstream_prepares_it(tmp_path):
    clip = engine.read_reference(write_clip(tmp_path / 'r.wav', seconds=2.0, rate=44100, channels=2,
                                            silence=0.5))
    reference = engine.prepare_reference(clip)
    assert reference.samples.dtype == np.float32
    assert reference.seconds == pytest.approx(2.05, abs=0.011)
    assert reference.frames == 1 + len(reference.samples) // 256
    # Loud enough already: left as it is.
    assert reference.rms > engine.TARGET_RMS
    assert np.sqrt(np.mean(np.square(reference.samples, dtype=np.float64))) == pytest.approx(reference.rms)
    quiet = engine.Clip(clip.samples * 0.1, clip.rate, clip.channels)
    prepared = engine.prepare_reference(quiet)
    assert np.sqrt(np.mean(np.square(prepared.samples, dtype=np.float64))) >= engine.TARGET_RMS
    assert prepared.rms == pytest.approx(reference.rms * 0.1, rel=0.01)


def test_the_longest_reference():
    assert engine.max_reference_seconds(960) == pytest.approx(5.12, abs=0.01)
    assert engine.max_reference_seconds(spec.FRAME_BUDGET) == engine.max_reference_seconds()


def test_declared_reference_limit_fits():
    # Subtitld cuts the clip to the voice's ref_max_seconds: it must fit whole.
    from f5_tts_haiku import voices
    [clone] = voices.voices()
    assert clone['ref_max_seconds'] == voices.REF_MAX_SECONDS
    assert 3.0 <= voices.REF_MAX_SECONDS <= engine.max_reference_seconds(spec.FRAME_BUDGET)

