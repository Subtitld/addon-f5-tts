"""tts.synthesize through the request handler and the frame loop, with a stand-in for the model.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: MIT

The requests, voice ids and error codes are f5_tts_addon.py's; the
transcript it can write with Whisper is required here.
"""

from __future__ import annotations

import io
import json
import logging
import os
import subprocess
import sys
import wave
from pathlib import Path

import pytest

from conftest import write_clip
from f5_tts_haiku import __main__ as addon
from f5_tts_haiku import ADDON_ID, __version__, engine, spec, text, voices

REPO = Path(__file__).resolve().parents[1]
TRANSCRIPT = 'This is what the reference says'


def _terminal(frames):
    final = [f for f in frames if f['type'] in ('result', 'error')]
    assert len(final) == 1, frames
    return final[0]


def _code(frames):
    return _terminal(frames)['data']['code']


@pytest.fixture
def ref(tmp_path):
    return write_clip(tmp_path / 'ref.wav', seconds=3.0)


def _params(ref, tmp_path, **extra):
    params = {'text': 'Hello there. How are you today?', 'voice': 'f5-clone', 'voice_ref_audio': str(ref),
              'voice_ref_text': TRANSCRIPT, 'output_path': str(tmp_path / 'line.wav')}
    params.update(extra)
    return params


def test_a_clone_speaks_from_the_reference_and_its_transcript(run, fake, ref, tmp_path):
    out = tmp_path / 'line.wav'
    frames = run(_params(ref, tmp_path))
    final = _terminal(frames)
    assert final['type'] == 'result', final
    data = final['data']
    assert data['path'] == str(out) and data['sample_rate'] == 24000 and data['channels'] == 1
    with wave.open(str(out), 'rb') as wav:
        assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (24000, 1, 2)
        assert abs(wav.getnframes() / 24000 - data['duration_sec']) < 1e-6
    # One pass: both sentences fit. The transcript ends as upstream ends it.
    assert [c['line'] for c in fake.calls] == ['Hello there. How are you today?']
    assert fake.calls[0]['reference_text'] == TRANSCRIPT + '.'
    assert fake.calls[0]['speed'] == 1.0
    # The reference as F5-TTS takes it: its silent ends cut, 50 ms of silence after it.
    assert abs(fake.calls[0]['reference_seconds'] - 3.05) < 0.02
    values = [f['data']['value'] for f in frames if f['type'] == 'progress']
    assert values == sorted(values)
    assert not out.with_name(out.name + '.part').exists()


def test_the_alias_voice_id_speaks_too(run, fake, ref, tmp_path):
    assert _terminal(run(_params(ref, tmp_path, voice='f5-tts-clone')))['type'] == 'result'


def test_no_transcript_is_a_clear_error(run, fake, ref, tmp_path):
    for transcript in (None, '', '   '):
        params = _params(ref, tmp_path, voice_ref_text=transcript)
        final = _terminal(run(params))
        assert final['data']['code'] == 'bad_params'
        assert 'transcript' in final['data']['message'] and 'Haiku' in final['data']['message']
    assert fake.loads == 0


def test_the_configured_defaults_are_used(run, fake, ref, tmp_path, monkeypatch):
    monkeypatch.setenv(f'{spec.ENV_PREFIX}_VOICE_REF_AUDIO', str(ref))
    monkeypatch.setenv(f'{spec.ENV_PREFIX}_VOICE_REF_TEXT', 'The default transcript.')
    final = _terminal(run({'text': 'One more line for you.', 'voice': 'f5-clone',
                           'output_path': str(tmp_path / 'o.wav')}))
    assert final['type'] == 'result', final
    assert fake.calls[0]['reference_text'] == 'The default transcript.'


def test_no_reference_is_refused(run, fake, tmp_path):
    frames = run({'text': 'Hi there, friend.', 'voice': 'f5-clone', 'voice_ref_text': TRANSCRIPT,
                  'output_path': str(tmp_path / 'o.wav')})
    assert _code(frames) == 'bad_params'
    frames = run({'text': 'Hi there, friend.', 'voice': 'f5-clone', 'voice_ref_text': TRANSCRIPT,
                  'voice_ref_audio': str(tmp_path / 'nothing.wav'), 'output_path': str(tmp_path / 'o.wav')})
    assert _code(frames) == 'bad_params'
    assert fake.loads == 0


def test_a_reference_longer_than_a_pass_takes_is_refused(run, fake, tmp_path):
    long = write_clip(tmp_path / 'long.wav', seconds=7.0)
    final = _terminal(run(_params(long, tmp_path)))
    assert final['data']['code'] == 'bad_params'
    assert 'at most 5.1 s' in final['data']['message'] and '7.0 s' in final['data']['message']
    assert fake.loads == 0


def test_silence_around_the_reference_does_not_count(run, fake, tmp_path):
    padded = write_clip(tmp_path / 'padded.wav', seconds=4.0, silence=2.0)
    assert _terminal(run(_params(padded, tmp_path)))['type'] == 'result'
    assert abs(fake.calls[0]['reference_seconds'] - 4.05) < 0.02


def test_a_bigger_frame_budget_takes_a_longer_reference(run, fake, tmp_path, monkeypatch):
    monkeypatch.setenv(f'{spec.ENV_PREFIX}_FRAME_BUDGET', '1600')
    long = write_clip(tmp_path / 'long.wav', seconds=7.0)
    assert _terminal(run(_params(long, tmp_path)))['type'] == 'result'
    assert fake.frame_budget == 1600


def test_an_unknown_voice_is_refused_before_loading(run, fake, ref, tmp_path):
    frames = run(_params(ref, tmp_path, voice='xtts-male-1'))
    assert _code(frames) == 'unsupported_voice'
    assert fake.loads == 0


def test_missing_params_are_refused(run, tmp_path):
    for params in ({}, {'text': 'x', 'voice': 'f5-clone'}, {'voice': 'f5-clone', 'output_path': 'o.wav'}):
        assert _code(run(params)) == 'bad_params'


def test_a_long_line_is_spoken_in_passes_with_a_seed_each(run, fake, ref, tmp_path):
    line = ' '.join(f'This is sentence number {n}, which goes on for a while to fill the pass.'
                    for n in range(1, 9))
    run(_params(ref, tmp_path, text=line, seed=100))
    assert len(fake.calls) > 1
    assert [c['seed'] for c in fake.calls] == list(range(100, 100 + len(fake.calls)))
    assert ' '.join(c['line'] for c in fake.calls) == line
    passes = len(fake.calls)
    fake.calls.clear()
    run(_params(ref, tmp_path, text=line))
    assert [c['seed'] for c in fake.calls] == [None] * passes


def test_a_pass_fits_the_frame_budget_left_by_the_reference(run, fake, tmp_path):
    """A pass holds the reference and the line: the longer the reference, the shorter each piece."""
    line = ' '.join(f'Sentence {n} is here.' for n in range(1, 30))
    counts = []
    for seconds in (1.0, 4.5):
        fake.calls.clear()
        clip = write_clip(tmp_path / f'r{seconds}.wav', seconds=seconds)
        run(_params(clip, tmp_path, text=line))
        counts.append(len(fake.calls))
        reference = engine.prepare_reference(engine.read_reference(clip))
        rate = reference.frames / (len(TRANSCRIPT) + 2)
        for call in fake.calls:
            assert reference.frames + rate * len(call['line']) + 40 <= spec.FRAME_BUDGET
    assert counts[0] < counts[1]


def test_chinese_is_read_as_pinyin(run, fake, ref, tmp_path):
    pytest.importorskip('jieba')
    pytest.importorskip('pypinyin')
    final = _terminal(run(_params(ref, tmp_path, text='中文，世界。', language='zh-cn')))
    assert final['type'] == 'result', final
    [call] = fake.calls
    vocab = text.Vocab.load(engine.model_root() / spec.MODEL_DIRNAME / spec.UPSTREAM_VOCAB)
    sp = vocab.spelling
    assert call['line'] == f' {sp["zhong1"]} {sp["wen2"]}， {sp["shi4"]} {sp["jie4"]}。'
    # Upstream counts the line's bytes (18) against the reference's; audio.cpp
    # counts characters (10): the speed makes up the difference.
    assert call['speed'] == pytest.approx((10 / (len(TRANSCRIPT) + 2)) / (18 / (len(TRANSCRIPT) + 2)))


def test_the_model_is_loaded_once(run, fake, ref, tmp_path):
    for _ in range(3):
        assert _terminal(run(_params(ref, tmp_path)))['type'] == 'result'
    assert fake.loads == 1


def test_a_cancel_between_passes_leaves_no_file(run, fake, ref, tmp_path):
    state = addon._Request('req-1')
    fake.on_call = lambda calls: state.cancel.set() if calls == 1 else None
    line = ' '.join(f'This is sentence number {n}, which goes on for a while to fill the pass.'
                    for n in range(1, 9))
    frames = run(_params(ref, tmp_path, text=line), state)
    assert _code(frames) == 'cancelled'
    assert len(fake.calls) == 1
    assert list(tmp_path.glob('line.wav*')) == []


def test_a_failing_model_is_one_error(run, fake, ref, monkeypatch, tmp_path):
    def broken(*args, **kwargs):
        raise engine.EngineError('boom')
    monkeypatch.setattr(engine, 'speak', broken)
    final = _terminal(run(_params(ref, tmp_path)))
    assert final['data']['code'] == 'internal' and 'boom' in final['data']['message']


def test_a_download_failure_is_retryable(run, fake, ref, monkeypatch, tmp_path):
    monkeypatch.setattr(engine, 'weights_present', lambda root: False)

    def offline(root, progress, cancel):
        raise engine.DownloadError('no network')
    monkeypatch.setattr(engine, 'ensure_weights', offline)
    final = _terminal(run(_params(ref, tmp_path)))
    assert final['data']['code'] == 'network_unavailable' and final['data']['retryable'] is True


def test_an_unreadable_reference_is_bad_params(run, fake, tmp_path, monkeypatch):
    monkeypatch.setattr(engine, '_find_ffmpeg', lambda: None)
    bad = tmp_path / 'ref.mp3'
    bad.write_bytes(b'not audio')
    assert _code(run(_params(bad, tmp_path))) == 'bad_params'
    silent = tmp_path / 'silent.wav'
    write_clip(silent, seconds=0.0, silence=1.0)
    assert _code(run(_params(silent, tmp_path))) == 'bad_params'


def test_the_device_setting_is_ignored_and_said_once(run, fake, ref, tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(addon, '_told_device', False)
    monkeypatch.setenv(f'{spec.ENV_PREFIX}_DEVICE', 'cuda')
    with caplog.at_level(logging.INFO, logger=addon.log.name):
        for _ in range(2):
            run(_params(ref, tmp_path))
    said = [r.getMessage() for r in caplog.records if 'device=cuda is ignored' in r.getMessage()]
    assert len(said) == 1


def test_threads_and_frame_budget_come_from_the_environment(monkeypatch):
    monkeypatch.delenv(f'{spec.ENV_PREFIX}_THREADS', raising=False)
    monkeypatch.delenv(f'{spec.ENV_PREFIX}_FRAME_BUDGET', raising=False)
    assert addon._threads() == 0 and addon._frame_budget() == spec.FRAME_BUDGET
    monkeypatch.setenv(f'{spec.ENV_PREFIX}_THREADS', '5')
    assert addon._threads() == 5
    monkeypatch.setenv(f'{spec.ENV_PREFIX}_THREADS', 'many')
    assert addon._threads() == 0
    monkeypatch.setenv(f'{spec.ENV_PREFIX}_FRAME_BUDGET', '100')
    assert addon._frame_budget() == 256
    monkeypatch.setenv(f'{spec.ENV_PREFIX}_FRAME_BUDGET', '99999')
    assert addon._frame_budget() == 2048


def test_the_frame_loop_answers_every_request(monkeypatch):
    frames: list[dict] = []
    monkeypatch.setattr(addon, 'write_frame', frames.append)
    started = []
    monkeypatch.setattr(addon, '_spawn', lambda rid, params: started.append((rid, params)))
    lines = [{'type': 'ready', 'host': 'test'},
             {'id': 'a', 'type': 'tts.synthesize', 'params': {'text': 'x'}},
             {'id': 'b', 'type': 'tts.synthesize', 'params': []},
             {'id': 'c', 'type': 'audio.separate', 'params': {}},
             {'type': 'cancel', 'data': {'target': 'zzz'}},
             {'type': 'shutdown'}]
    stream = io.BytesIO(b'not json\n' + b''.join(json.dumps(line).encode() + b'\n' for line in lines))
    monkeypatch.setattr(addon, '_PROTO_IN', stream)
    assert addon._main_loop() == 0
    assert started == [('a', {'text': 'x'})]
    assert [(f['id'], f['data']['code']) for f in frames] == [('b', 'bad_params'), ('c', 'bad_params')]
    assert 'zzz' in addon._pending_cancel
    addon._pending_cancel.discard('zzz')


def test_a_cancel_before_its_request_cancels_it(run, fake, ref, tmp_path, monkeypatch):
    frames: list[dict] = []
    monkeypatch.setattr(addon, 'write_frame', frames.append)
    addon._pending_cancel.add('early')
    monkeypatch.setattr(addon.threading, 'Thread', _InlineThread)
    addon._spawn('early', _params(ref, tmp_path))
    assert _code(frames) == 'cancelled'
    assert fake.loads == 0


class _InlineThread:
    def __init__(self, target, name=None, daemon=None):
        self._target = target

    def start(self):
        self._target()

    def is_alive(self):
        return False

    def join(self, timeout=None):
        pass


def test_hello_names_the_task_voices_and_languages():
    hello = addon.hello()
    assert hello['addon'] == ADDON_ID and hello['version'] == __version__ and hello['protocol'] == 1
    [capability] = hello['capabilities']
    assert capability['task'] == 'tts.synthesize' and capability['voice_clone'] is True
    assert [v['id'] for v in capability['voices']] == ['f5-clone']
    assert capability['languages'] == voices.LANGUAGES


def test_the_process_says_hello_and_leaves_on_shutdown(tmp_path):
    """The real entry point, as tools/build_haiku.py's boot.py runs it (python -I)."""
    env = dict(os.environ, PYTHONPATH='')
    proc = subprocess.run([sys.executable, '-I', '-c',
                           f'import sys; sys.path.insert(0, {str(REPO)!r}); '
                           'from f5_tts_haiku.__main__ import main; sys.exit(main())'],
                          input='{"type": "ready"}\n{"type": "shutdown"}\n', capture_output=True, text=True,
                          timeout=60, env=env)
    assert proc.returncode == 0, proc.stderr
    lines = [json.loads(line) for line in proc.stdout.splitlines()]
    assert len(lines) == 1 and lines[0]['type'] == 'hello'


@pytest.mark.parametrize('flag', ['--version'])
def test_version_flag(flag):
    proc = subprocess.run([sys.executable, '-m', 'f5_tts_haiku', flag], capture_output=True, text=True,
                          cwd=REPO, timeout=60)
    assert proc.stdout.strip() == f'{ADDON_ID}-addon {__version__}'


def test_the_steps_are_upstreams_unless_set(run, fake, ref, tmp_path, monkeypatch):
    assert _terminal(run(_params(ref, tmp_path)))['type'] == 'result'
    assert fake.calls[-1]['options'] == {'num_inference_steps': '32'}
    monkeypatch.setenv('F5_TTS_NUM_INFERENCE_STEPS', '8')
    assert _terminal(run(_params(ref, tmp_path)))['type'] == 'result'
    assert fake.calls[-1]['options'] == {'num_inference_steps': '8'}
