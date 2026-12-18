"""F5-TTS add-on for Subtitld, Haiku build: the JSON-line protocol.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: MIT

Serves `tts.synthesize` with F5-TTS v1 Base run by audio.cpp on the CPU (see
engine.py), where the other platforms' build (f5_tts_addon.py) runs it on
PyTorch, which Haiku does not have. The weights (1.4 GB) download on the
first line, into the host's model cache; nothing else leaves the machine.

Wire format: one JSON object per line on stdin/stdout, as f5_tts_addon.py
speaks it. Stderr is free-form logging.

    request   {type: tts.synthesize, id, params: {text, voice, output_path,
               voice_ref_audio?, voice_ref_text?, seed?, language?}}
    progress  {value, message}
    result    {path, duration_sec, sample_rate, channels}: 16-bit mono WAV, 24 kHz

The voice is `f5-clone` (or `f5-tts-clone`), which clones voice_ref_audio
(or the configured default). Unlike the other platforms, the reference's
transcript is required (voice_ref_text, or the configured default): they
write it with Whisper when it is missing, and Whisper does not run here. The
reference may last at most engine.max_reference_seconds() once its silent
ends are cut off (half of what one pass of the model holds); a longer one is
refused, as audio.cpp would cut its audio but not its transcript. A line in
English or Chinese (or both) is spoken: Chinese is read as pinyin, as
upstream reads it (text.py). `language` is not needed, as on the other
platforms.

Settings (Configure, passed as F5_TTS_<KEY>): voice_ref_audio and
voice_ref_text, the defaults; device is ignored (audio.cpp runs on the CPU).
F5_TTS_THREADS sets audio.cpp's threads (0: the cores), F5_TTS_FRAME_BUDGET
the mel frames of one pass (spec.FRAME_BUDGET; more takes more memory).

One line at a time; a second waits for the first. A line is spoken in
passes of a sentence or more (as many as fit in one pass), so a cancel stops
it between two passes, or stops the download, which resumes next time.
"""

from __future__ import annotations

import errno
import json
import logging
import os
import platform
import sys
import threading
import time
import traceback
from pathlib import Path

import numpy as np

from f5_tts_haiku import ADDON_ID, PROTOCOL_VERSION, __version__, engine, spec, text, voices

TASK = 'tts.synthesize'

ERR_BAD_PARAMS = 'bad_params'
ERR_UNSUPPORTED_VOICE = 'unsupported_voice'
ERR_MODEL_MISSING = 'model_missing'
ERR_INTERNAL = 'internal'
ERR_CANCELLED = 'cancelled'
ERR_OOM = 'oom'
ERR_DISK_FULL = 'disk_full'
ERR_NETWORK = 'network_unavailable'

log = logging.getLogger(ADDON_ID)


# ---------------------------------------------------------------------------
# stdio ownership + protocol frames
# ---------------------------------------------------------------------------
_PROTO_IN = None   # binary reader for host frames
_PROTO_OUT = None  # binary writer for our frames
_proto_lock = threading.Lock()


def _claim_protocol_stdio() -> None:
    """Give the protocol exclusive use of the real stdin/stdout.

    fd-level, not just `sys.stdout = sys.stderr`: native code (audio.cpp,
    ggml) may write to fd 1 directly. Falls back to the Python-level swap if
    the fd dance fails.
    """
    global _PROTO_IN, _PROTO_OUT
    try:
        sys.stdout.flush()
        in_fd = os.dup(0)
        out_fd = os.dup(1)
        devnull = os.open(os.devnull, os.O_RDONLY)
        try:
            os.dup2(devnull, 0)
        finally:
            os.close(devnull)
        os.dup2(2, 1)
        _PROTO_IN = os.fdopen(in_fd, 'rb')
        _PROTO_OUT = os.fdopen(out_fd, 'wb')
    except (OSError, ValueError, AttributeError):
        _PROTO_IN = sys.stdin.buffer
        _PROTO_OUT = sys.stdout.buffer
    sys.stdin = open(os.devnull, encoding='utf-8')  # stray input() -> EOFError
    sys.stdout = sys.stderr                        # stray print() -> the log


def write_frame(frame: dict) -> None:
    data = (json.dumps(frame, ensure_ascii=False) + '\n').encode('utf-8')
    out = _PROTO_OUT if _PROTO_OUT is not None else sys.stdout.buffer
    with _proto_lock:
        try:
            out.write(data)
            out.flush()
        except (BrokenPipeError, OSError, ValueError):
            pass  # host went away; the frame loop exits on the next empty read


def emit_progress(rid: str, value: float, message: str = '') -> None:
    write_frame({'id': rid, 'type': 'progress',
                 'data': {'value': max(0.0, min(1.0, float(value))), 'message': message}})


def emit_error(rid: str, code: str, message: str, retryable: bool = False) -> None:
    write_frame({'id': rid, 'type': 'error',
                 'data': {'code': code, 'message': message, 'retryable': retryable}})


def emit_result(rid: str, data: dict) -> None:
    write_frame({'id': rid, 'type': 'result', 'data': data})


class _AddonError(Exception):
    """An expected failure that already knows its protocol code."""

    def __init__(self, code: str, message: str, retryable: bool = False):
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = retryable


# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------
def _int_option(key: str, default: int, low: int, high: int) -> int:
    raw = engine.env_option(key)
    if not raw:
        return default
    try:
        return max(low, min(high, int(float(raw))))
    except (TypeError, ValueError):
        log.warning('%s=%r is not a number; using %d', key, raw, default)
        return default


def _threads() -> int:
    return _int_option('threads', 0, 0, 256)


def _frame_budget() -> int:
    return _int_option('frame_budget', spec.FRAME_BUDGET, 256, 2048)


def _steps() -> int:
    """F5_TTS_NUM_INFERENCE_STEPS: upstream's 32 by default; 16 or 8 take half
    or a quarter of the time on Haiku's CPU, the voice a little rougher."""
    return _int_option('num_inference_steps', 32, 4, 64)


def _seed(raw) -> int | None:
    if raw in (None, ''):
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        log.warning('seed=%r is not a whole number; sampling without one', raw)
        return None


_told_device = False


def _say_device_once() -> None:
    global _told_device
    device = engine.env_option('device')
    if device and device != 'cpu' and not _told_device:
        _told_device = True
        log.info('this is the Haiku build: audio.cpp runs F5-TTS on the CPU (device=%s is ignored)', device)


# ---------------------------------------------------------------------------
# The model: loaded on first use, shared by every request
# ---------------------------------------------------------------------------
_loaded: engine.Loaded | None = None
_loaded_key: tuple[int, int] | None = None
_vocab: text.Vocab | None = None
_model_lock = threading.Lock()   # held for the whole line: one session, one line at a time


def _size(count: int) -> str:
    return f'{count / 1e9:.2f} GB' if count >= 1e9 else f'{count / 1e6:.0f} MB'


def _load_model(rid: str, cancelled, threads: int, frame_budget: int) -> tuple[engine.Loaded, text.Vocab]:
    """Download (once) and load. The caller holds _model_lock."""
    global _loaded, _loaded_key, _vocab
    key = (threads, frame_budget)
    if _loaded is not None and _loaded_key == key and _vocab is not None:
        return _loaded, _vocab
    if _loaded is not None:
        engine.close(_loaded)
        _loaded = None
    root = engine.model_root()
    if not engine.weights_present(root):
        emit_progress(rid, 0.0, f'Downloading {spec.MODEL_NAME} ({_size(engine.missing_bytes(root))}, once)...')
        last = [0.0]

        def progress(done: int, total: int) -> None:
            now = time.monotonic()
            if now - last[0] < 1.0 and done < total:
                return
            last[0] = now
            emit_progress(rid, 0.3 * (done / total if total else 1.0),
                          f'Downloading {spec.MODEL_NAME}: {_size(done)} of {_size(total)}')

        log.info('weights missing in %s; downloading', root)
        try:
            engine.ensure_weights(root, progress, cancelled)
        except engine.DownloadError as exc:
            raise _AddonError(ERR_NETWORK, f'Could not download {spec.MODEL_NAME}: {exc}', retryable=True) from exc
        except OSError as exc:
            if getattr(exc, 'errno', None) == errno.ENOSPC:
                raise _AddonError(ERR_DISK_FULL, f'Out of disk space downloading {spec.MODEL_NAME} to {root} '
                                                 f'(it needs {_size(engine.MODEL_BYTES)}).') from exc
            raise
    emit_progress(rid, 0.3, f'Loading {spec.MODEL_NAME}...')
    started = time.monotonic()
    try:
        _vocab = text.Vocab.load(root / spec.MODEL_DIRNAME / spec.UPSTREAM_VOCAB)
        _loaded = engine.load(root, threads, frame_budget)
    except engine.EngineError as exc:
        raise _AddonError(ERR_MODEL_MISSING if 'missing' in str(exc) else ERR_INTERNAL,
                          f'{spec.MODEL_NAME} could not be loaded: {exc}') from exc
    _loaded_key = key
    log.info('%s loaded in %.1fs, %d threads%s, %d frames a pass', spec.MODEL_NAME, time.monotonic() - started,
             _loaded.threads,
             f' on CPUs {_loaded.cpus[0]}-{_loaded.cpus[-1]} (the performance cores)' if _loaded.cpus else '',
             frame_budget)
    return _loaded, _vocab


# ---------------------------------------------------------------------------
# The request
# ---------------------------------------------------------------------------
class _Request:
    def __init__(self, rid: str):
        self.rid = rid
        self.cancel = threading.Event()
        self.thread: threading.Thread | None = None


_active: dict[str, _Request] = {}
_pending_cancel: set[str] = set()   # cancels that came before their request
_active_lock = threading.Lock()


def _reference(params: dict) -> tuple[Path, str]:
    """The clip the line is spoken in the voice of, and what it says; or an _AddonError."""
    speaker_wav = params.get('voice_ref_audio') or engine.env_option('voice_ref_audio') or ''
    if not speaker_wav:
        raise _AddonError(ERR_BAD_PARAMS,
                          'f5-clone voice requires `voice_ref_audio` (path to a reference clip of at most '
                          f'{engine.max_reference_seconds(_frame_budget()):.1f} s, with its transcript)')
    path = Path(os.path.expanduser(str(speaker_wav)))
    if not path.is_file():
        raise _AddonError(ERR_BAD_PARAMS, f'voice_ref_audio path does not exist: {speaker_wav}')
    transcript = params.get('voice_ref_text') or engine.env_option('voice_ref_text') or ''
    if not isinstance(transcript, str) or not transcript.strip():
        raise _AddonError(ERR_BAD_PARAMS,
                          'The Haiku build of F5-TTS needs the reference clip\'s transcript '
                          '(`voice_ref_text`, or "Reference clip transcript" in the add-on\'s settings): '
                          'it cannot write one itself, as the other platforms do with Whisper.')
    return path, transcript


def _check_length(reference: engine.Reference, frame_budget: int) -> None:
    longest = engine.max_reference_seconds(frame_budget)
    if reference.frames > frame_budget // 2:
        raise _AddonError(ERR_BAD_PARAMS,
                          f'The voice reference lasts {reference.seconds:.1f} s once its silent ends are cut off; '
                          f'the Haiku build of F5-TTS takes at most {longest:.1f} s. Pick a shorter clip, '
                          f'with its transcript.')


# audio.cpp's bounds on a reference's pace, in mel frames a character
# (synthesize.cpp: between 14 and 2.5 characters a second).
FRAMES_PER_CHAR_MIN = spec.FRAMES_PER_SECOND / 14.0
FRAMES_PER_CHAR_MAX = spec.FRAMES_PER_SECOND / 2.5


def plan(line: str, reference: engine.Reference, ref_encoded: str, ref_text: str, vocab: text.Vocab,
         frame_budget: int) -> list[tuple[str, float]]:
    """The passes of the model for `line`: (encoded text, speed) each.

    audio.cpp paces a pass on the reference's voiced frames a character,
    kept between 2.5 and 14 characters a second; upstream on all of its
    frames, unbounded. Tried both ways: audio.cpp's bounds keep a line from
    being rushed when the reference is fast, so only the count (characters,
    not UTF-8 bytes: text.speed_factor) is brought to upstream's."""
    ref_chars = max(1, len(ref_encoded) + (1 if ref_encoded[-1:].isascii() else 0))
    rate = min(max(reference.frames / ref_chars, FRAMES_PER_CHAR_MIN), FRAMES_PER_CHAR_MAX)
    room = frame_budget - reference.frames - 40              # audio.cpp pads a pass by 40 frames
    max_chars = max(12, int(room / rate * 0.9))
    cache: dict[str, tuple[str, float]] = {}

    def encoded(piece: str) -> tuple[str, float]:
        """The piece as audio.cpp reads it, and how much upstream's estimate
        stretches it (text.speed_factor: 1.0 but where there is Chinese)."""
        if piece not in cache:
            enc = vocab.encode(text.tokens(piece))
            cache[piece] = (enc, text.speed_factor(ref_text, ref_encoded, piece, enc))
        return cache[piece]

    def measure(piece: str) -> float:
        """The piece's length in characters at the reference's pace."""
        enc, factor = encoded(piece)
        return len(enc) / factor

    passes = []
    for piece in text.pieces(line, max_chars, measure):
        enc, factor = encoded(piece)
        passes.append((enc, factor))
    return passes


def handle_synthesize(state: _Request, params: dict) -> None:
    rid = state.rid
    line = params.get('text')
    voice_id = params.get('voice')
    output_path = params.get('output_path')
    if not line or not voice_id or not output_path or not isinstance(line, str):
        emit_error(rid, ERR_BAD_PARAMS, 'text, voice, and output_path are all required')
        return
    if voice_id not in voices.ALIASES:
        emit_error(rid, ERR_UNSUPPORTED_VOICE, f'unknown voice id: {voice_id!r} (only f5-clone is supported)')
        return
    seed = _seed(params.get('seed'))
    _say_device_once()
    cancelled = state.cancel.is_set
    output = Path(output_path)
    part = output.with_name(output.name + '.part')
    frame_budget = _frame_budget()
    steps = _steps()
    try:
        if cancelled():
            raise engine.Cancelled()
        reference_path, transcript = _reference(params)
        reference = engine.prepare_reference(engine.read_reference(reference_path))
        _check_length(reference, frame_budget)
        emit_progress(rid, 0.02, f'Waiting for {spec.MODEL_NAME}...')
        with _model_lock:
            if cancelled():
                raise engine.Cancelled()
            loaded, vocab = _load_model(rid, cancelled, _threads(), frame_budget)
            ref_text = text.reference_text(transcript)
            ref_encoded = vocab.encode(text.tokens(ref_text))
            passes = plan(line, reference, ref_encoded, ref_text, vocab, frame_budget)
            if not passes:
                raise _AddonError(ERR_BAD_PARAMS, 'the text has nothing to say')
            started = time.monotonic()
            emit_progress(rid, 0.4, 'Synthesizing...')
            audio: list[np.ndarray] = []
            for index, (encoded, speed) in enumerate(passes):
                if cancelled():
                    raise engine.Cancelled()
                # A seed makes a take repeatable; another seed is another take.
                audio.append(engine.speak(loaded, encoded, reference, ref_encoded,
                                          seed=None if seed is None else seed + index, speed=speed,
                                          options={'num_inference_steps': str(steps)}))
                emit_progress(rid, 0.4 + 0.55 * (index + 1) / len(passes), 'Synthesizing...')
            took = time.monotonic() - started
        if cancelled():
            raise engine.Cancelled()
        samples = np.concatenate(audio)
        output.parent.mkdir(parents=True, exist_ok=True)
        duration = engine.write_wav(part, samples)
        os.replace(part, output)
        log.info('%s: %.1f s of speech in %.1f s (%d pass(es), reference %.1f s)', rid, duration, took,
                 len(passes), reference.seconds)
    except engine.Cancelled:
        log.info('%s: cancelled', rid)
        emit_error(rid, ERR_CANCELLED, 'cancelled')
        return
    except _AddonError as exc:
        log.warning('%s failed: [%s] %s', rid, exc.code, exc.message)
        emit_error(rid, exc.code, exc.message, exc.retryable)
        return
    except engine.UnreadableReference as exc:
        emit_error(rid, ERR_BAD_PARAMS, str(exc))
        return
    except MemoryError:
        emit_error(rid, ERR_OOM, f'Out of memory. {spec.MODEL_NAME} needs about {spec.RAM_GB:g} GB free.')
        return
    except OSError as exc:
        log.exception('%s failed', rid)
        code = ERR_DISK_FULL if exc.errno == errno.ENOSPC else ERR_INTERNAL
        emit_error(rid, code, f'synthesize failed: {exc}')
        return
    except Exception as exc:  # noqa: BLE001 - every path must end in one terminal frame
        log.exception('%s failed', rid)
        if 'out of memory' in str(exc).lower():
            emit_error(rid, ERR_OOM, f'Out of memory: {exc}')
        else:
            emit_error(rid, ERR_INTERNAL, f'synthesize failed: {exc}')
        return
    finally:
        try:
            part.unlink()
        except OSError:
            pass

    if duration <= 0.0:
        emit_error(rid, ERR_INTERNAL, 'the model gave no speech for this line; try again')
        return
    emit_progress(rid, 0.99, 'Finalizing...')
    emit_result(rid, {'path': str(output), 'duration_sec': duration,
                      'sample_rate': spec.SAMPLE_RATE, 'channels': 1})


def _spawn(rid: str, params: dict) -> None:
    state = _Request(rid)
    with _active_lock:
        if rid in _pending_cancel:
            _pending_cancel.discard(rid)
            state.cancel.set()
        _active[rid] = state

    def _run():
        try:
            handle_synthesize(state, params)
        except BaseException:  # noqa: BLE001
            log.exception('worker crashed')
            tail = traceback.format_exc().strip().splitlines()[-1]
            emit_error(rid, ERR_INTERNAL, f'worker crashed: {tail}')
        finally:
            with _active_lock:
                _active.pop(rid, None)

    thread = threading.Thread(target=_run, name=f'{ADDON_ID}-{rid}', daemon=True)
    state.thread = thread
    thread.start()


# ---------------------------------------------------------------------------
# Handshake + frame loop
# ---------------------------------------------------------------------------
def hello() -> dict:
    return {
        'type': 'hello',
        'protocol': PROTOCOL_VERSION,
        'addon': ADDON_ID,
        'version': __version__,
        'capabilities': [{'task': TASK, 'languages': voices.languages(), 'voices': voices.voices(),
                          'voice_clone': True}],
    }


def _read_frame() -> dict | None:
    source = _PROTO_IN if _PROTO_IN is not None else sys.stdin.buffer
    line = source.readline()
    if not line:
        return None  # stdin closed: the host went away
    raw = line.decode('utf-8', errors='replace').strip().lstrip('\ufeff')
    if not raw:
        return {}
    try:
        frame = json.loads(raw)
    except ValueError:
        return {}
    return frame if isinstance(frame, dict) else {}


def _main_loop() -> int:
    while True:
        frame = _read_frame()
        if frame is None:
            log.info('stdin closed; exiting')
            return 0
        if not frame:
            continue
        ftype = frame.get('type')
        rid = frame.get('id', '')
        if ftype == 'shutdown':
            log.info('shutdown received; exiting')
            return 0
        if ftype == 'cancel':
            target = (frame.get('data') or {}).get('target') or frame.get('target')
            if isinstance(target, str) and target:
                with _active_lock:
                    state = _active.get(target)
                    if state is None:
                        _pending_cancel.add(target)
                if state is not None:
                    log.info('cancel %s', target)
                    state.cancel.set()
            continue
        if ftype == TASK:
            params = frame.get('params')
            params = {} if params is None else params
            if not isinstance(rid, str) or not rid:
                log.warning('%s without id', TASK)
                continue
            if not isinstance(params, dict):
                emit_error(rid, ERR_BAD_PARAMS, 'params must be an object')
                continue
            _spawn(rid, params)
            continue
        if not rid:
            continue    # host control frames (`ready`) need no answer
        emit_error(rid, ERR_BAD_PARAMS, f'unknown request type: {ftype!r}')


def _stop_workers(budget_sec: float = 3.5) -> bool:
    """Cancel and join every worker. True when none is left running.

    The host allows 5 s between `shutdown` and SIGTERM, so stay under it.
    """
    with _active_lock:
        states = list(_active.values())
    for state in states:
        state.cancel.set()
    deadline = time.monotonic() + budget_sec
    for state in states:
        if state.thread is not None:
            state.thread.join(timeout=max(0.0, deadline - time.monotonic()))
    return not any(s.thread is not None and s.thread.is_alive() for s in states)


def _self_test() -> int:
    """Load audio.cpp and find F5-TTS in it, turn Chinese into tokens (jieba
    and pypinyin), and, when the weights are there, speak a short line
    cloned from a tone (which checks the pipeline, not the voice)."""
    import ssl

    families = engine.families()
    if spec.FAMILY not in families:
        raise SystemExit(f'audio.cpp has no {spec.FAMILY} family, only {families}')
    report = {
        'ok': True,
        'version': __version__,
        'runtime': engine.runtime_version(),
        'families': families,
        'threads': engine.default_threads(),
        'frame_budget': _frame_budget(),
        'num_inference_steps': _steps(),
        'max_reference_seconds': round(engine.max_reference_seconds(_frame_budget()), 2),
        'tokens': ''.join(text.tokens('你好')),
        'openssl': ssl.OPENSSL_VERSION,
    }
    root = engine.model_root()
    report['model'] = engine.weights_present(root)
    if report['model']:
        vocab = text.Vocab.load(root / spec.MODEL_DIRNAME / spec.UPSTREAM_VOCAB)
        rate = spec.SAMPLE_RATE
        t = np.arange(2 * rate) / rate
        tone = engine.Clip((0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), rate, 1)
        loaded = engine.load(root, 0, _frame_budget())
        try:
            reference = engine.prepare_reference(tone)
            ref = vocab.encode(text.tokens(text.reference_text('Hello')))
            report['frames'] = len(engine.speak(loaded, vocab.encode(text.tokens('Hello.')), reference, ref,
                                                seed=1, options={'num_inference_steps': '4'}))
        finally:
            engine.close(loaded)
    engine._ssl_context()
    print(json.dumps(report), file=sys.__stdout__, flush=True)
    return 0


def main() -> int:
    if '--version' in sys.argv[1:]:
        print(f'{ADDON_ID}-addon {__version__}', flush=True)
        return 0
    logging.basicConfig(
        level=(engine.env_option('addon_log_level') or 'INFO').upper(),
        format=f'[{ADDON_ID}] %(levelname)s %(message)s',
        stream=sys.stderr,
    )
    if '--self-test' in sys.argv[1:]:
        return _self_test()
    _claim_protocol_stdio()
    log.info('%s-addon %s (Haiku build) on %s %s, python %s', ADDON_ID, __version__, platform.system(),
             platform.machine(), platform.python_version())
    write_frame(hello())
    rc = 1
    try:
        rc = _main_loop()
    except KeyboardInterrupt:
        rc = 130
    except Exception:  # noqa: BLE001
        log.exception('main loop crashed')
        rc = 1
    finally:
        _stop_workers()
    return rc


if __name__ == '__main__':
    code = main()
    # Leave without interpreter shutdown: a line may still be inside audio.cpp,
    # and normal teardown could free what it is using. Every frame is flushed.
    sys.stderr.flush()
    os._exit(code)
