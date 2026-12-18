"""Shared fixtures: a stand-in for the model, and a request run through the handler.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import string
import sys
import wave
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from f5_tts_haiku import __main__ as addon  # noqa: E402
from f5_tts_haiku import engine, spec  # noqa: E402

# A small vocabulary laid out as F5-TTS's: the space first, characters, then
# pinyin syllables; Windows line ends, as F5-TTS's vocab.txt has.
TEST_TOKENS = ([' '] + [c for c in string.printable if c not in string.whitespace]
               + ['，', '。', '！', '？', '、'] + ['ni3', 'hao3', 'shi4', 'jie4', 'zhong1', 'wen2', 'ma5'])


def write_vocab(path: Path, tokens: list[str] = TEST_TOKENS) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(''.join(f'{token}\r\n' for token in tokens).encode('utf-8'))
    return path


def write_clip(path: Path, seconds: float = 2.0, rate: int = 22050, channels: int = 1,
               silence: float = 0.0) -> Path:
    """A 16-bit WAV of noise, as a voice reference (broadband, as speech is: audio.cpp
    counts a pure tone as silence); `silence` seconds of nothing either side."""
    tone = np.clip(np.random.default_rng(0).standard_normal(int(seconds * rate)) * 0.15, -1, 1)
    pad = np.zeros(int(silence * rate))
    pcm = (np.concatenate([pad, tone, pad]) * 32767).astype('<i2')
    with wave.open(str(path), 'wb') as out:
        out.setnchannels(channels)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(np.repeat(pcm, channels).tobytes())
    return path


class FakeModel:
    """Speaks every pass as a twentieth of a second per character; records what it was asked."""

    def __init__(self):
        self.loads = 0
        self.calls: list[dict] = []
        self.on_call = None

    def load(self, root, threads=0, frame_budget=spec.FRAME_BUDGET):
        self.loads += 1
        self.frame_budget = frame_budget
        return engine.Loaded(lib=None, registry=None, model=None, session=None, threads=threads or 4)

    def speak(self, loaded, line, reference, reference_text, seed=None, speed=1.0, options=None):
        self.calls.append({'line': line, 'reference_text': reference_text, 'seed': seed, 'speed': speed,
                           'options': dict(options or {}),
                           'reference_seconds': reference.seconds})
        if self.on_call is not None:
            self.on_call(len(self.calls))
        frames = int(0.05 * spec.SAMPLE_RATE * len(line))
        return (0.2 * np.sin(np.arange(frames) * 0.05)).astype(np.float32)


@pytest.fixture
def fake(monkeypatch, tmp_path):
    model = FakeModel()
    monkeypatch.setattr(engine, 'load', model.load)
    monkeypatch.setattr(engine, 'speak', model.speak)
    monkeypatch.setattr(engine, 'close', lambda loaded: None)
    monkeypatch.setattr(engine, 'weights_present', lambda root: True)
    monkeypatch.setattr(addon, '_loaded', None)
    monkeypatch.setattr(addon, '_loaded_key', None)
    monkeypatch.setattr(addon, '_vocab', None)
    monkeypatch.setenv('SUBTITLD_MODELS_DIR', str(tmp_path / 'models'))
    for key in ('THREADS', 'VOICE_REF_AUDIO', 'VOICE_REF_TEXT', 'DEVICE', 'MODEL_DIR', 'FRAME_BUDGET'):
        monkeypatch.delenv(f'{spec.ENV_PREFIX}_{key}', raising=False)
    write_vocab(tmp_path / 'models' / 'f5-tts' / spec.MODEL_DIRNAME / spec.UPSTREAM_VOCAB)
    return model


@pytest.fixture
def run(fake, monkeypatch):
    """run(params) -> frames: one tts.synthesize request through the handler."""
    frames: list[dict] = []
    monkeypatch.setattr(addon, 'write_frame', frames.append)

    def _run(params: dict, state=None):
        state = state or addon._Request('req-1')
        frames.clear()
        addon.handle_synthesize(state, params)
        return list(frames)
    return _run


def pytest_configure(config):
    config.addinivalue_line('markers', "weights: needs the model's weights and audio.cpp")
