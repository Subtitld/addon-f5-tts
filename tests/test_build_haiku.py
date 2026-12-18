"""tools/build_haiku.py packs what the add-on needs, with its licences.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: MIT

Packs build/assets/ as built on this system (--any-platform): the layout and
the manifest are what a Haiku build gives, the libraries are not.
"""

from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import pytest

from f5_tts_haiku import __version__, voices

REPO = Path(__file__).resolve().parents[1]

pytestmark = pytest.mark.skipif(not (REPO / 'build' / 'assets' / 'native.json').is_file(),
                                reason='audio.cpp is not built (tools/build_native.py)')


def test_the_zip(tmp_path):
    sys.path.insert(0, str(REPO / 'tools'))
    try:
        import build_haiku
    finally:
        sys.path.remove(str(REPO / 'tools'))
    with pytest.raises(SystemExit, match='not Haiku'):
        build_haiku.main(['--out', str(tmp_path)])
    wheels = tmp_path / 'wheels'
    wheels.mkdir()
    import subprocess
    subprocess.run([sys.executable, '-m', 'pip', 'wheel', '--quiet', '--no-deps',
                    '-r', str(REPO / 'haiku' / 'requirements.txt'), '-w', str(wheels)], check=True)
    assert build_haiku.main(['--out', str(tmp_path), '--any-platform', '--wheels', str(wheels)]) == 0
    archive = tmp_path / f'f5-tts-{__version__}-haiku-x86_64.zip'
    with zipfile.ZipFile(archive) as zf:
        names = set(zf.namelist())
        manifest = json.loads(zf.read('manifest.json'))
        launcher = zf.read(manifest['executable']).decode()
        mode = zf.getinfo(manifest['executable']).external_attr >> 16
        boot = zf.read('bin/boot.py').decode()
        licences = zf.read('THIRD_PARTY_LICENSES/README.md').decode()
    assert mode & 0o111
    assert 'exec /boot/system/bin/python3.14 -I "$here/boot.py"' in launcher
    assert 'from f5_tts_haiku.__main__ import main' in boot and 'os._exit(code)' in boot
    for required in ('LICENSE', 'README.md', 'bin/app/f5_tts_haiku/__main__.py', 'bin/app/f5_tts_haiku/text.py',
                     'bin/app/build/assets/audiocpp/libaudiocpp.so.0', 'bin/app/build/assets/native.json',
                     'THIRD_PARTY_LICENSES/README.md', 'THIRD_PARTY_LICENSES/models/CC-BY-NC-4.0.txt',
                     'THIRD_PARTY_LICENSES/models/vocos-MIT.txt', 'THIRD_PARTY_LICENSES/f5-tts/LICENSE',
                     'THIRD_PARTY_LICENSES/audiocpp/LICENSE',
                     'THIRD_PARTY_LICENSES/audiocpp/0001-f5_tts-DiT-graph-from-a-backend-arena-on-the-CPU.patch',
                     'bin/lib/jieba/__init__.py', 'bin/lib/jieba/dict.txt', 'bin/lib/pypinyin/__init__.py'):
        assert required in names, required
    assert [n for n in names if n.startswith('THIRD_PARTY_LICENSES/python/jieba/')]
    assert [n for n in names if n.startswith('THIRD_PARTY_LICENSES/python/pypinyin/')]
    assert 'f5-tts/LICENSE' in licences
    assert not [n for n in names if '__pycache__' in n]
    assert manifest['languages'] == voices.LANGUAGES
    assert [f['key'] for f in manifest['config_schema']['fields']] == ['voice_ref_audio', 'voice_ref_text']
