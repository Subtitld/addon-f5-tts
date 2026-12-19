"""manifest.json agrees with both builds: identity, version, platforms, voices, the Haiku overlay.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: MIT

One manifest serves every platform: F5-TTS on PyTorch on Linux, macOS and
Windows (f5_tts_addon.py), and F5-TTS through audio.cpp on Haiku
(f5_tts_haiku/), whose archive carries it with HAIKU_OVERRIDES put in.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

from f5_tts_haiku import ADDON_ID, __version__, engine, spec, voices

REPO = Path(__file__).resolve().parents[1]
MANIFEST = json.loads((REPO / 'manifest.json').read_text(encoding='utf-8'))


def _tools():
    sys.path.insert(0, str(REPO / 'tools'))
    try:
        import assemble_licences
        import build_haiku
        import build_native
    finally:
        sys.path.remove(str(REPO / 'tools'))
    return build_native, build_haiku, assemble_licences


def test_identity_and_version():
    assert MANIFEST['id'] == ADDON_ID
    assert MANIFEST['executable'] == f'bin/{ADDON_ID}-addon'
    assert MANIFEST['tasks'] == ['tts.synthesize']
    pyproject = (REPO / 'pyproject.toml').read_text(encoding='utf-8')
    assert re.search(r'^version = "([^"]+)"', pyproject, re.M).group(1) == __version__
    wrapper = (REPO / 'f5_tts_addon.py').read_text(encoding='utf-8')
    assert re.search(r"^VERSION = '([^']+)'", wrapper, re.M).group(1) == __version__
    assert MANIFEST['version'] == __version__ == '26.12.2'


def test_haiku_is_a_platform_on_haikuports_python_and_numpy():
    assert MANIFEST['platforms'] == ['linux', 'macos', 'windows', 'haiku']
    assert MANIFEST['haiku_packages'] == ['python3.14', 'numpy_python3.14']


def test_the_voice_and_languages_are_the_other_platforms():
    assert [v['id'] for v in voices.voices()] == [v['id'] for v in MANIFEST['voices']]
    assert voices.LANGUAGES == MANIFEST['languages']
    wrapper = (REPO / 'f5_tts_addon.py').read_text(encoding='utf-8')
    assert "voice_id not in ('f5-clone', 'f5-tts-clone')" in wrapper
    assert voices.ALIASES == ('f5-clone', 'f5-tts-clone')
    for key in ('voice_ref_audio', 'voice_ref_text'):
        assert f"F5_TTS_{key.upper()}" in wrapper


def test_the_haiku_manifest():
    _native, build_haiku, _licences = _tools()
    haiku = build_haiku.haiku_manifest(MANIFEST)
    assert haiku['id'] == ADDON_ID and haiku['version'] == __version__
    assert haiku['executable'] == MANIFEST['executable']
    assert haiku['languages'] == voices.LANGUAGES
    assert [v['id'] for v in haiku['voices']] == ['f5-clone']
    assert haiku['voices'][0]['requires'] == ['voice_ref_audio', 'voice_ref_text']
    assert [f['key'] for f in haiku['config_schema']['fields']] == ['voice_ref_audio', 'voice_ref_text']
    assert 'Required on Haiku' in haiku['config_schema']['fields'][1]['help']
    assert haiku['compute'] == 'cpu' and haiku['gpu'] == 'none'
    assert [m['repo'] for m in haiku['models']] == [spec.MODEL_REPO, spec.VOCOS_REPO]
    assert round(sum(m['size_mb'] for m in haiku['models'])) == round(engine.MODEL_BYTES / 1e6)
    assert haiku['disk_required_mb'] > engine.MODEL_BYTES / 2**20
    assert haiku['ram_required_mb'] >= spec.RAM_GB * 1024
    assert 'CC-BY-NC-4.0' in haiku['license'] and 'transcript' in haiku['summary']
    # The repository's manifest, the other platforms', is left as it was.
    assert [f['key'] for f in MANIFEST['config_schema']['fields']] == [
        'device', 'voice_ref_audio', 'voice_ref_text', 'skip_ref_text']


def test_the_licence_files_are_committed():
    for name in ('README.md', spec.MODEL_LICENCE, spec.VOCOS_LICENCE):
        assert (REPO / 'THIRD_PARTY_LICENSES' / 'models' / name).is_file()
    assert (REPO / 'THIRD_PARTY_LICENSES' / 'f5-tts' / 'LICENSE').is_file()


def test_the_patches_are_all_there():
    build_native, _haiku, assemble_licences = _tools()
    assert [p.name for p in build_native.platform_patches('haiku')] == list(build_native.HAIKU_PATCHES)
    build_native.check_haiku_patches()  # passes with all four
    real = build_native.platform_patches
    try:
        build_native.platform_patches = lambda platform: real(platform)[:3]
        with pytest.raises(SystemExit, match='0004-ggml-allocations-not-committed'):
            build_native.check_haiku_patches()
    finally:
        build_native.platform_patches = real
    assert assemble_licences.HAIKU_PATCHES == build_native.HAIKU_PATCHES
    assert [p.name for p in build_native.PATCHES[:1]] == [
        '0001-f5_tts-DiT-graph-from-a-backend-arena-on-the-CPU.patch']
    assert build_native.COMMIT == '61c7838baf1f7f34769b5b7bd369c0d78edf9535'


def test_the_spec_is_consistent():
    assert spec.TASK == 'tts' and spec.FAMILY == spec.CMAKE_MODEL == 'f5_tts'
    assert spec.SAMPLE_RATE == 24000
    assert 256 <= spec.FRAME_BUDGET <= 2048
    for _folder, _name, _repo, revision, _remote, size, sha in spec.MODEL_FILES:
        assert size > 0 and re.fullmatch(r'[0-9a-f]{64}', sha) and re.fullmatch(r'[0-9a-f]{40}', revision)


def test_cpu_lists_parse():
    assert engine._cpu_list('0-3,8,10-11\n') == [0, 1, 2, 3, 8, 10, 11]
