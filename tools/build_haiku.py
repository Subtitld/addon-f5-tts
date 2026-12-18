"""Build the Haiku release zip.

    python3.14 tools/build_haiku.py [--out DIR] [--wheels DIR]

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: MIT

On Linux, macOS and Windows the add-on is F5-TTS on PyTorch, frozen by the
release workflow. Haiku has no PyTorch (and PyInstaller has no Haiku
bootloader), so there the add-on is f5_tts_haiku/: F5-TTS run by audio.cpp,
on HaikuPorts' Python. The zip holds, under the folder the manifest's
`executable` names:

    bin/f5-tts-addon         shell launcher (the manifest's executable)
    bin/boot.py              puts app/ and lib/ on sys.path, calls main()
    bin/app/                 the add-on's Haiku package
    bin/app/build/assets/    audio.cpp's library and its ggml libraries
    bin/lib/                 pure-Python wheels from haiku/requirements.txt (jieba and
                             pypinyin: text.py's, for Chinese)

plus manifest.json, LICENSE, README.md and THIRD_PARTY_LICENSES/ (assembled by
tools/assemble_licences.py) at the root, as on the other platforms. numpy
comes from the Haiku packages the manifest lists in `haiku_packages`;
Subtitld checks they are installed and offers to install the missing ones
with pkgman.

The zip's manifest.json is the repository's with what differs on Haiku put
in (HAIKU_OVERRIDES, and the voices and languages from voices.py): the same
voice and languages, the transcript required, the reference's shorter limit,
no device setting and no setting to skip the transcript.

build/assets/ goes where a run from source finds it, next to the package, so
the add-on needs no Haiku case to find audio.cpp.

audio.cpp is built on Haiku, so this runs there (the build VM), not in the
release workflow; the zip is attached to the release by hand:

    python3.14 tools/build_native.py
    python3.14 tools/build_haiku.py

Haiku's Python has no pip: make the wheels haiku/requirements.txt lists on
another computer (`pip wheel --no-deps -r haiku/requirements.txt -w wheels/`;
jieba comes as a source archive only, which that builds into a pure-Python
wheel), copy them over, and pass --wheels wheels/.

--any-platform packs build/assets/ built on another system, for a test of
the packing there; that zip is no Haiku archive.
"""

from __future__ import annotations

import argparse
import json
import shutil
import stat
import subprocess
import sys
import tempfile
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from f5_tts_haiku import __version__, engine, spec, voices  # noqa: E402

PLATFORM_LABEL = 'haiku-x86_64'

LAUNCHER = '''#!/bin/sh
# Subtitld add-on launcher for Haiku: runs the add-on on HaikuPorts' Python.
# Shell builtins and the package's own path only: the add-on may be started
# with a PATH that has neither dirname nor Python on it.
case $0 in */*) here=${{0%/*}} ;; *) here=. ;; esac
here=$(cd "$here" && pwd -P)
exec /boot/system/bin/{python} -I "$here/boot.py" "$@"
'''

# -I: no PYTHONPATH, user site or script folder from whoever started us
# (Subtitld's own environment must not leak into the add-on). os._exit: a
# line may still be inside audio.cpp when the host says shutdown.
BOOT = '''import os
import sys

here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(here, 'app'), os.path.join(here, 'lib')]
sys.argv[0] = os.path.join(here, {exe_name!r})

from {module} import {function}

code = {function}()
sys.stderr.flush()
os._exit(code)
'''

_LONGEST = engine.max_reference_seconds()

HAIKU_OVERRIDES = {
    'display_name': 'F5-TTS (offline + voice clone)',
    'summary': ('Voice-clone-only neural TTS based on F5-TTS_v1_Base, the Haiku build: run by audio.cpp on '
                f'the CPU. English + Chinese; needs a reference clip of up to {_LONGEST:.0f} seconds and its '
                f'transcript. 1.4 GB model downloaded on first use, about {spec.RAM_GB:g} GB of memory, '
                'much slower than the line plays.'),
    'license': ('MIT (wrapper, F5-TTS code, ggml, cJSON, libyaml, jieba, pypinyin, Vocos) + Apache-2.0 '
                '(audio.cpp) + CC-BY-NC-4.0 (F5-TTS weights) — non-commercial only'),
    'compute': 'cpu',
    'gpu': 'none',
    'models': [
        {'id': 'f5-tts-v1-base', 'display_name': 'F5-TTS v1 Base (safetensors)', 'repo': spec.MODEL_REPO,
         'revision': spec.MODEL_REVISION, 'size_mb': 1349, 'bundled': False},
        {'id': 'vocos-mel-24khz', 'display_name': 'Vocos mel 24 kHz vocoder', 'repo': spec.VOCOS_REPO,
         'revision': spec.VOCOS_REVISION, 'size_mb': 54, 'bundled': False},
    ],
    'disk_required_mb': 2048,
    'ram_required_mb': int(spec.RAM_GB * 1024),
    'config_schema': {'fields': [
        {
            'key': 'voice_ref_audio',
            'type': 'file',
            'label': f'Default voice reference (up to {_LONGEST:.0f} s, mono WAV recommended)',
            'help': ('Required by F5-TTS. On Haiku it may last at most '
                     f'{_LONGEST:.1f} seconds once its silent ends are cut off. '
                     'Per-speaker overrides set in the speaker panel take precedence.'),
        },
        {
            'key': 'voice_ref_text',
            'type': 'string',
            'label': 'Reference clip transcript',
            'help': ('Required on Haiku: what the reference clip says, word for word. (The other platforms '
                     'write it with Whisper when it is empty; the Haiku build cannot.)'),
        },
    ]},
}


def haiku_manifest(manifest: dict) -> dict:
    out = dict(manifest)
    out.update(HAIKU_OVERRIDES)
    out['voices'] = voices.voices()
    out['languages'] = voices.languages()
    return out


def _entry_point(pyproject: dict, exe_name: str) -> tuple[str, str]:
    """`module`, `function` of the console script named like the executable."""
    scripts = pyproject.get('project', {}).get('scripts', {})
    target = scripts.get(exe_name)
    if not target:
        raise SystemExit(f'FATAL: pyproject.toml has no [project.scripts] entry {exe_name!r}')
    module, _, function = target.partition(':')
    return module, function or 'main'


def _python_for(manifest: dict) -> str:
    """The HaikuPorts Python the add-on runs on, from `haiku_packages`."""
    for name in manifest.get('haiku_packages') or []:
        if name.startswith('python3.') and '_' not in name:
            return name
    raise SystemExit('FATAL: manifest.json haiku_packages names no python3.x package')


def _write(path: Path, text: str, executable: bool = False) -> None:
    path.write_text(text, encoding='utf-8', newline='\n')
    if executable:
        path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def _zip(folder: Path, archive: Path) -> None:
    """Zip `folder`'s contents, keeping Unix modes (the launcher must stay
    executable; Subtitld puts the bits back on extraction)."""
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(folder.rglob('*')):
            if path.is_file():
                zf.write(path, path.relative_to(folder).as_posix())


def _wheels(requirements: Path, wheels: Path | None, target: Path) -> None:
    """Pure-Python wheels into lib/: from --wheels on Haiku (no pip there), else made with pip."""
    if wheels is None:
        # `pip wheel`, as jieba is a source archive only; anything with
        # native code must be a Haiku package, and is refused below.
        made = Path(tempfile.mkdtemp(prefix='wheels-'))
        subprocess.run([sys.executable, '-m', 'pip', 'wheel', '--quiet', '--no-deps', '-w', str(made),
                        '-r', str(requirements)], check=True)
        wheels = made
    found = sorted(wheels.glob('*.whl'))
    wanted = [line.split('==')[0].strip().lower() for line in requirements.read_text(encoding='utf-8').splitlines()
              if line.strip() and not line.lstrip().startswith('#')]
    names = [wheel.name.split('-')[0].lower() for wheel in found]
    missing = [name for name in wanted if name.replace('-', '_') not in names]
    if missing:
        raise SystemExit(f'FATAL: no wheel for {", ".join(missing)} in {wheels}')
    for wheel in found:
        if not wheel.name.endswith('-py3-none-any.whl') and not wheel.name.endswith('-py2.py3-none-any.whl'):
            raise SystemExit(f'FATAL: {wheel.name} is not a pure-Python wheel')
        with zipfile.ZipFile(wheel) as zf:
            zf.extractall(target)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--out', type=Path, default=ROOT, help='where the zip goes (default: repo root)')
    parser.add_argument('--wheels', type=Path, help='a folder of pure-Python wheels for haiku/requirements.txt')
    parser.add_argument('--any-platform', action='store_true',
                        help='pack build/assets/ built on another system (a test; not a Haiku archive)')
    args = parser.parse_args(argv)

    manifest = json.loads((ROOT / 'manifest.json').read_text(encoding='utf-8'))
    pyproject = tomllib.loads((ROOT / 'pyproject.toml').read_text(encoding='utf-8'))
    if 'haiku' not in (manifest.get('platforms') or []):
        raise SystemExit('FATAL: manifest.json platforms has no "haiku"')
    if manifest['version'] != __version__:
        raise SystemExit(f'FATAL: manifest.json is {manifest["version"]}, f5_tts_haiku is {__version__}')

    exe_rel = Path(manifest['executable'])
    exe_name = exe_rel.name
    module, function = _entry_point(pyproject, exe_name)
    packages = pyproject.get('tool', {}).get('setuptools', {}).get('packages') or [module.split('.')[0]]

    staging = ROOT / 'release-staging-haiku'
    shutil.rmtree(staging, ignore_errors=True)
    bundle = staging / exe_rel.parent
    (bundle / 'app').mkdir(parents=True)
    for package in packages:
        shutil.copytree(ROOT / package, bundle / 'app' / package,
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))

    requirements = ROOT / 'haiku' / 'requirements.txt'
    (bundle / 'lib').mkdir()
    if requirements.is_file():
        _wheels(requirements, args.wheels, bundle / 'lib')

    assets = ROOT / 'build' / 'assets'
    if not (assets / 'native.json').is_file():
        raise SystemExit('FATAL: build/assets/ is not built. Run tools/build_native.py on Haiku first.')
    built_on = json.loads((assets / 'native.json').read_text(encoding='utf-8')).get('platform')
    if built_on != 'haiku' and not args.any_platform:
        raise SystemExit(f'FATAL: build/assets/ was built on {built_on}, not Haiku. Run tools/build_native.py '
                         'on Haiku first.')
    shutil.copytree(assets, bundle / 'app' / 'build' / 'assets', symlinks=True)

    _write(bundle / exe_name, LAUNCHER.format(python=_python_for(manifest)), executable=True)
    _write(bundle / 'boot.py', BOOT.format(exe_name=exe_name, module=module, function=function))

    _write(staging / 'manifest.json', json.dumps(haiku_manifest(manifest), indent=2, ensure_ascii=False) + '\n')
    for name in ('LICENSE', 'README.md'):
        shutil.copy2(ROOT / name, staging / name)
    sys.path.insert(0, str(ROOT / 'tools'))
    import assemble_licences
    assemble_licences.assemble(bundle, staging / 'THIRD_PARTY_LICENSES', haiku=built_on == 'haiku')

    args.out.mkdir(parents=True, exist_ok=True)
    archive = args.out / f'{manifest["id"]}-{manifest["version"]}-{PLATFORM_LABEL}.zip'
    archive.unlink(missing_ok=True)
    _zip(staging, archive)
    print(archive)
    return 0


if __name__ == '__main__':
    sys.exit(main())
