#!/usr/bin/env python3
"""Assemble THIRD_PARTY_LICENSES/ for the Haiku archive, and refuse native code without a notice.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: MIT

Only the Haiku build is assembled here (tools/build_haiku.py runs this); the
other platforms' archives are F5-TTS on PyTorch frozen by the release
workflow, which ships the repository's LICENSE and README.md as before.

Besides the add-on's own code (LICENSE, MIT), the Haiku archive carries
audio.cpp (Apache-2.0), built by tools/build_native.py, with ggml (MIT),
cJSON (MIT) and libyaml (MIT) compiled in; jieba (MIT) and pypinyin (MIT)
in lib/; and, in text.py, upstream F5-TTS's convert_char_to_pinyin (MIT).
Python is not in it: the add-on runs on HaikuPorts' python3.14 package (and
numpy's), which come with their own licences. models/README.md describes the
model, which is downloaded on first use, and its licences (CC BY-NC 4.0 for
F5-TTS's weights, MIT for the Vocos vocoder).

The notices committed in THIRD_PARTY_LICENSES/ are copied as they are;
audio.cpp's own (its licence, the patches of ours applied to it, and the
licences of what the library compiles in) from build/licences/audiocpp/,
where tools/build_native.py puts them.

Then every native file in the bundle (ELF, Mach-O or PE, whatever its name)
must match a rule below, and the notice that rule names must be in the output.
Anything else fails the build: a library new to the bundle has to come with its
licence before it ships. The result is indexed in THIRD_PARTY_LICENSES/README.md.

    python tools/assemble_licences.py --bundle release-staging-haiku/bin \
        --out release-staging-haiku/THIRD_PARTY_LICENSES
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from f5_tts_haiku import spec  # noqa: E402  (the model's licence files)
AUDIOCPP_LICENCES = REPO_ROOT / 'build' / 'licences' / 'audiocpp'

# (pattern on the lower-cased file name, notice inside THIRD_PARTY_LICENSES/, component)
RULES = [
    (r'^(lib)?audiocpp[\d.]*\.(so|dylib|dll)', 'audiocpp/LICENSE', 'audio.cpp'),
    (r'^(lib)?ggml(-base|-cpu-[\w]+)?[\d.]*\.(so|dylib|dll)', 'audiocpp/third_party/ggml/LICENSE', 'ggml'),
]
_COMPILED = [(re.compile(pattern), notice, component) for pattern, notice, component in RULES]

# The patches every Haiku build of audio.cpp carries (tools/build_native.py
# refuses to build without them); the licences record them, and ours to
# F5-TTS in audio.cpp (tools/patches/*.patch), on every platform.
HAIKU_PATCHES = (
    '0001-binary-mmap-on-Haiku.patch',
    '0002-binary-discard-by-remapping-on-Haiku.patch',
    '0003-backend-one-threadpool-per-CPU-backend-on-Haiku.patch',
    '0004-ggml-allocations-not-committed-on-Haiku.patch',
)

OWN_PATCHES = sorted((REPO_ROOT / 'tools' / 'patches').glob('*.patch'))

_MACHO_MAGIC = {b'\xfe\xed\xfa\xce', b'\xfe\xed\xfa\xcf', b'\xce\xfa\xed\xfe',
                b'\xcf\xfa\xed\xfe', b'\xca\xfe\xba\xbe', b'\xbe\xba\xfe\xca'}


def is_native(path: Path) -> bool:
    with path.open('rb') as handle:
        head = handle.read(4)
    return head == b'\x7fELF' or head[:2] == b'MZ' or head in _MACHO_MAGIC


def rule_for(name: str) -> tuple[str, str] | None:
    lowered = name.lower()
    for pattern, notice, component in _COMPILED:
        if pattern.search(lowered):
            return notice, component
    return None


def assemble(bundle: Path, out: Path, haiku: bool = True) -> list[tuple[str, str, str]]:
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(REPO_ROOT / 'THIRD_PARTY_LICENSES', out)
    if not (AUDIOCPP_LICENCES / 'LICENSE').is_file():
        raise SystemExit(f'FATAL: no {AUDIOCPP_LICENCES / "LICENSE"}; run tools/build_native.py')
    shutil.copytree(AUDIOCPP_LICENCES, out / 'audiocpp')

    rows: list[tuple[str, str, str]] = []
    problems: list[str] = []
    for path in sorted(p for p in bundle.rglob('*') if p.is_file() and not p.is_symlink()):
        relative = 'bin/' + path.relative_to(bundle).as_posix()
        if not is_native(path):
            continue
        match = rule_for(path.name)
        if match is None:
            problems.append(f'{relative}: native file with no licence rule')
            continue
        notice, component = match
        if not (out / notice).is_file():
            problems.append(f'{relative}: {component} needs THIRD_PARTY_LICENSES/{notice}, which is not there')
            continue
        rows.append((relative, component, notice))
    if not any(row[1] == 'audio.cpp' for row in rows):
        problems.append('the bundle has no audio.cpp')
    # Pure-Python wheels in lib/: each one's own licence files, from its dist-info.
    for dist in sorted((bundle / 'lib').glob('*.dist-info')):
        name = dist.name.split('-', 1)[0]
        notices = [p for p in sorted(dist.rglob('*')) if p.is_file() and p.suffix != '.toml'
                   and (p.name.upper().startswith(('LICENSE', 'LICENCE', 'COPYING', 'NOTICE'))
                        or 'licenses' in (part.lower() for part in p.relative_to(dist).parts[:-1]))]
        committed = sorted((out / 'python' / name).glob('*')) if (out / 'python' / name).is_dir() else []
        if not notices and not committed:
            # jieba's source archive, the only form it is published in, has no
            # licence file: its notice is committed in THIRD_PARTY_LICENSES/python/.
            problems.append(f'bin/lib/{dist.name} has no licence file')
            continue
        (out / 'python' / name).mkdir(parents=True, exist_ok=True)
        for notice in notices:
            shutil.copyfile(notice, out / 'python' / name / notice.name)
        first = notices[0].name if notices else committed[0].name
        rows.append((f'bin/lib/{name}/', name, f'python/{name}/{first}'))
    # text.py carries upstream F5-TTS's convert_char_to_pinyin, under its MIT licence.
    rows.append(('bin/app/f5_tts_haiku/text.py', 'F5-TTS (convert_char_to_pinyin)', 'f5-tts/LICENSE'))
    required = ['audiocpp/LICENSE', 'audiocpp/third_party/ggml/LICENSE', 'audiocpp/third_party/cJSON/LICENSE',
                'audiocpp/third_party/libyaml/License', 'models/README.md', f'models/{spec.MODEL_LICENCE}',
                f'models/{spec.VOCOS_LICENCE}', 'f5-tts/LICENSE']
    required += [f'audiocpp/{patch.name}' for patch in OWN_PATCHES]
    if haiku:
        required += [f'audiocpp/{name}' for name in HAIKU_PATCHES]
    for notice in required:
        if not (out / notice).is_file():
            problems.append(f'THIRD_PARTY_LICENSES/{notice} is not there')
    if problems:
        raise SystemExit('FATAL: licences are incomplete:\n  ' + '\n  '.join(problems))

    patches = sorted(p.name for p in (out / 'audiocpp').glob('*.patch'))
    lines = ['# Third-party licences', '',
             'What this add-on carries besides its own code (LICENSE), and the notice in this folder that covers it.',
             'Python is not in the archive: the add-on runs on the python3.14 and numpy packages of the system.',
             'Pure-Python packages it carries are in `bin/lib/`.', '',
             'audio.cpp is built from its source at the commit `bin/app/build/assets/native.json` names'
             + (', with these changes of ours: ' + ', '.join(f'[audiocpp/{n}](audiocpp/{n})' for n in patches) + '.'
                if patches else '.'), '',
             'The model is downloaded on first use: see [models/README.md](models/README.md).', '',
             '| File | Component | Notice |', '|------|-----------|--------|']
    lines += [f'| `{relative}` | {component} | [{notice}]({notice}) |' for relative, component, notice in rows]
    (out / 'README.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return rows


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--bundle', type=Path, required=True, help="the archive's bin/ folder")
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    native = json.loads((REPO_ROOT / 'build' / 'assets' / 'native.json').read_text(encoding='utf-8'))
    rows = assemble(args.bundle, args.out, haiku=native.get('platform') == 'haiku')
    print(f'{len(rows)} bundled file(s) covered:')
    for relative, component, notice in rows:
        print(f'  {relative}  ->  {notice}  ({component})')
    return 0


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
