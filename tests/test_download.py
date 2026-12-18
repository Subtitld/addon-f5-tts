"""The weights download: pinned files, resumed after an interruption, refused when they do not check out.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: MIT

The fixture gives the spec a small model of its own, from two repositories
(as the checkpoint and the vocoder are), served from a local stand-in for
Hugging Face.
"""

from __future__ import annotations

import hashlib
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from conftest import TEST_TOKENS
from f5_tts_haiku import ADDON_ID, engine, spec, text

REPO, REVISION = 'someone/test-tts', 'a' * 40
VOCODER_REPO, VOCODER_REVISION = 'someone/test-vocoder', 'b' * 40
VOCAB = ''.join(f'{t}\r\n' for t in TEST_TOKENS).encode('utf-8')
# (folder, file name, repository, revision, path in the repository, contents)
FILES = [
    ('Model', 'model_9.safetensors', REPO, REVISION, 'Model/model_9.safetensors', bytes(range(256)) * 400),
    ('Model', 'vocab.upstream.txt', REPO, REVISION, 'Model/vocab.txt', VOCAB),
    ('Vocoder', 'vocoder.bin', VOCODER_REPO, VOCODER_REVISION, 'vocoder.bin', b'vocoder' * 100),
]
BIG = FILES[0]


class _Hub(BaseHTTPRequestHandler):
    served: dict[str, bytes] = {}
    ignore_range = False
    requests: list[tuple[str, str | None]] = []

    def do_GET(self):  # noqa: N802
        data = self.served.get(self.path)
        self.requests.append((self.path, self.headers.get('Range')))
        if data is None:
            self.send_error(404)
            return
        start = 0
        wanted = self.headers.get('Range')
        if wanted and not self.ignore_range:
            start = int(wanted.split('=', 1)[1].split('-', 1)[0])
            self.send_response(206)
            self.send_header('Content-Range', f'bytes {start}-{len(data) - 1}/{len(data)}')
        else:
            self.send_response(200)
        body = data[start:]
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def _url(entry) -> str:
    _folder, _name, repo, revision, remote, _data = entry
    return f'/{repo}/resolve/{revision}/{remote}'


@pytest.fixture
def downloading(monkeypatch):
    """A spec whose model downloads FILES."""
    monkeypatch.setattr(spec, 'MODEL_DIRNAME', 'Model')
    monkeypatch.setattr(spec, 'VOCOS_DIRNAME', 'Vocoder')
    monkeypatch.setattr(spec, 'CHECKPOINT', 'model_9.safetensors')
    monkeypatch.setattr(spec, 'VOCOS_FILE', 'vocoder.bin')
    monkeypatch.setattr(spec, 'MODEL_FILES', tuple(
        (folder, name, repo, revision, remote, len(data), hashlib.sha256(data).hexdigest())
        for folder, name, repo, revision, remote, data in FILES))
    monkeypatch.delenv(f'{spec.ENV_PREFIX}_MODEL_DIR', raising=False)


@pytest.fixture
def hub(downloading, monkeypatch, tmp_path):
    _Hub.served = {_url(entry): entry[5] for entry in FILES}
    _Hub.ignore_range = False
    _Hub.requests = []
    server = ThreadingHTTPServer(('127.0.0.1', 0), _Hub)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv('HF_ENDPOINT', f'http://127.0.0.1:{server.server_address[1]}')
    yield tmp_path / 'root'
    server.shutdown()


def _never():
    return False


def test_downloads_every_file_and_writes_the_vocab_audiocpp_reads(hub):
    seen = []
    engine.ensure_weights(hub, lambda done, total: seen.append((done, total)), _never)
    for folder, name, _repo, _rev, _remote, data in FILES:
        assert (hub / folder / name).read_bytes() == data
    vocab = (hub / 'Model' / 'vocab.txt').read_text(encoding='utf-8').split('\n')
    assert vocab[:-1] == text.Vocab(TEST_TOKENS).audiocpp_lines()
    assert engine.weights_present(hub)
    total = sum(len(entry[5]) for entry in FILES)
    assert seen[-1] == (total, total)
    assert [done for done, _ in seen] == sorted(done for done, _ in seen)
    assert engine.checkpoint_path(hub) == hub / 'Model' / 'model_9.safetensors'
    assert engine.vocos_path(hub) == hub / 'Vocoder' / 'vocoder.bin'

    _Hub.requests.clear()
    engine.ensure_weights(hub, lambda *a: None, _never)
    assert _Hub.requests == []  # nothing fetched again


def test_a_lost_vocab_is_written_again(hub):
    engine.ensure_weights(hub, lambda *a: None, _never)
    (hub / 'Model' / 'vocab.txt').unlink()
    assert not engine.weights_present(hub)
    _Hub.requests.clear()
    engine.ensure_weights(hub, lambda *a: None, _never)
    assert engine.weights_present(hub) and _Hub.requests == []


def test_an_interrupted_download_resumes(hub):
    (hub / 'Model').mkdir(parents=True)
    data = BIG[5]
    (hub / 'Model' / 'model_9.safetensors.part').write_bytes(data[:30000])
    assert engine.missing_bytes(hub) == sum(len(e[5]) for e in FILES) - 30000
    engine.ensure_weights(hub, lambda *a: None, _never)
    assert (hub / 'Model' / 'model_9.safetensors').read_bytes() == data
    assert (_url(BIG), 'bytes=30000-') in _Hub.requests


def test_a_server_ignoring_the_range_still_gives_the_whole_file(hub):
    (hub / 'Model').mkdir(parents=True)
    (hub / 'Model' / 'model_9.safetensors.part').write_bytes(BIG[5][:500])
    _Hub.ignore_range = True
    engine.ensure_weights(hub, lambda *a: None, _never)
    assert (hub / 'Model' / 'model_9.safetensors').read_bytes() == BIG[5]


def test_a_file_that_does_not_match_its_sha256_is_discarded(hub):
    _Hub.served[_url(BIG)] = bytes(len(BIG[5]))
    with pytest.raises(engine.DownloadError, match='sha256'):
        engine.ensure_weights(hub, lambda *a: None, _never)
    assert not (hub / 'Model' / 'model_9.safetensors').exists()
    assert not (hub / 'Model' / 'model_9.safetensors.part').exists()
    assert not engine.weights_present(hub)


def test_a_missing_file_on_the_server_is_an_error(hub):
    del _Hub.served[_url(FILES[2])]
    with pytest.raises(engine.DownloadError, match='HTTP 404'):
        engine.ensure_weights(hub, lambda *a: None, _never)


def test_cancel_keeps_what_was_downloaded(hub):
    calls = []

    def cancel():
        calls.append(1)
        return len(calls) > 3

    with pytest.raises(engine.Cancelled):
        engine.ensure_weights(hub, lambda *a: None, cancel)
    assert not engine.weights_present(hub)


def test_a_folder_given_by_the_user_is_used_as_it_is(downloading, monkeypatch, tmp_path):
    monkeypatch.setenv(f'{spec.ENV_PREFIX}_MODEL_DIR', str(tmp_path))
    assert engine.model_root() == tmp_path
    with pytest.raises(engine.DownloadError, match='lacks'):
        engine.ensure_weights(tmp_path, lambda *a: None, _never)
    for folder, name, _repo, _rev, _remote, data in FILES:
        (tmp_path / folder).mkdir(exist_ok=True)
        (tmp_path / folder / name).write_bytes(data if name.startswith('vocab') else b'x')
    assert not engine.weights_present(tmp_path)  # no vocab.txt for audio.cpp yet
    engine.ensure_weights(tmp_path, lambda *a: None, _never)
    assert engine.weights_present(tmp_path)


def test_the_weights_go_to_the_hosts_model_cache(downloading, monkeypatch, tmp_path):
    monkeypatch.setenv('SUBTITLD_MODELS_DIR', str(tmp_path))
    assert engine.model_root() == tmp_path / ADDON_ID
    assert engine.checkpoint_path(engine.model_root()) == tmp_path / ADDON_ID / 'Model' / 'model_9.safetensors'


def test_the_pinned_files_are_f5_ttss_own():
    """What F5-TTS's Python package downloads for F5TTS_v1_Base and its Vocos vocoder."""
    remotes = [(repo, remote) for _f, _n, repo, _rev, remote, _s, _h in spec.MODEL_FILES]
    assert remotes == [('SWivid/F5-TTS', 'F5TTS_v1_Base/model_1250000.safetensors'),
                       ('SWivid/F5-TTS', 'F5TTS_v1_Base/vocab.txt'),
                       ('charactr/vocos-mel-24khz', 'pytorch_model.bin')]
    assert spec.CHECKPOINT == 'model_1250000.safetensors' and spec.VOCOS_FILE == 'pytorch_model.bin'
    assert all(len(rev) == 40 for _f, _n, _r, rev, _p, _s, _h in spec.MODEL_FILES)
    assert 1.40e9 < engine.MODEL_BYTES < 1.41e9
