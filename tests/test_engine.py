"""audio.cpp as built by tools/build_native.py: loaded, typed, and speaking.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: MIT

Needs build/assets/audiocpp/ (run tools/build_native.py first; skipped
without it). The tests marked `weights` also need the weights, already in
$SUBTITLD_MODELS_DIR/f5-tts/ (or the folder $F5_TTS_MODEL_DIR names); they
speak with 4 steps instead of 32, which checks the pipeline in a fraction of
the time.
"""

from __future__ import annotations

import numpy as np
import pytest

from f5_tts_haiku import engine, spec, text

pytestmark = pytest.mark.skipif(not (engine.runtime_dir() / 'libaudiocpp.so.0').is_file(),
                                reason='audio.cpp is not built (tools/build_native.py)')
needs_weights = pytest.mark.skipif(not engine.weights_present(engine.model_root()),
                                   reason=f'no {spec.MODEL_NAME} weights in {engine.model_root()}')
FAST = {'num_inference_steps': '4'}


def test_the_library_has_the_family():
    assert engine.runtime_version().startswith('audio.cpp 0.9.5 (C ABI 0.')
    assert spec.FAMILY in engine.families()


def test_a_missing_library_is_reported(monkeypatch, tmp_path):
    monkeypatch.setattr(engine, '_lib', None)
    monkeypatch.setenv(f'{spec.ENV_PREFIX}_AUDIOCPP_DIR', str(tmp_path))
    with pytest.raises(engine.EngineError, match='missing'):
        engine.load_library()


def test_a_model_that_is_not_there_fails_cleanly(tmp_path):
    with pytest.raises(engine.EngineError):
        engine.load(tmp_path, threads=1)


def test_threads():
    assert engine.default_threads() >= 1
    cpus = engine.performance_cpus()
    assert cpus == sorted(cpus)


@pytest.fixture(scope='module')
def loaded():
    model = engine.load(engine.model_root(), threads=0)
    yield model
    engine.close(model)


@pytest.fixture(scope='module')
def vocab():
    return text.Vocab.load(engine.model_root() / spec.MODEL_DIRNAME / spec.UPSTREAM_VOCAB)


def _tone(seconds=2.0):
    t = np.arange(int(seconds * spec.SAMPLE_RATE)) / spec.SAMPLE_RATE
    return engine.prepare_reference(engine.Clip((0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32),
                                                spec.SAMPLE_RATE, 1))


@pytest.mark.weights
@needs_weights
def test_it_speaks_and_a_seed_repeats_a_take(loaded, vocab):
    ref = vocab.encode(text.tokens(text.reference_text('A tone for a voice')))
    line = vocab.encode(text.tokens('Good morning, everyone.'))
    first = engine.speak(loaded, line, _tone(), ref, seed=5, options=FAST)
    again = engine.speak(loaded, line, _tone(), ref, seed=5, options=FAST)
    assert first.dtype == np.float32 and np.isfinite(first).all()
    assert 0.6 < len(first) / spec.SAMPLE_RATE < 5.0
    assert np.array_equal(first, again)


@pytest.mark.weights
@needs_weights
def test_a_bad_option_is_an_engine_error(loaded, vocab):
    ref = vocab.encode(text.tokens('Hello.'))
    with pytest.raises(engine.EngineError):
        engine.speak(loaded, 'Hello.', _tone(), ref, options={'num_inference_steps': '0'})
