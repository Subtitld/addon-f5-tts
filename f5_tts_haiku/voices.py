"""The Haiku build's voices and languages.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: MIT

F5-TTS has no voices of its own: it always clones a reference clip, so the
one voice is the other platforms' `f5-clone` (manifest.json), and
f5_tts_addon.py's alias `f5-tts-clone` is taken too.
"""

from __future__ import annotations

CLONE = 'f5-clone'
ALIASES = ('f5-clone', 'f5-tts-clone')

# The other platforms' voice, but for its name and needs: the reference is
# shorter here (engine.max_reference_seconds()), and its transcript is
# required, as Subtitld's other clone add-ons on audio.cpp declare it.
VOICES = [
    {'id': CLONE, 'language': '*',
     'display_name': 'Custom voice (clone from a reference of up to 5 seconds, with its transcript)',
     'requires': ['voice_ref_audio', 'voice_ref_text'], 'clone': True},
]

# What F5-TTS v1 Base was trained on, as on the other platforms. Each was
# checked by reading lines back with Whisper (README.md, "On Haiku").
LANGUAGES = ['en', 'zh-cn']


def voices() -> list[dict]:
    return [dict(voice) for voice in VOICES]


def languages() -> list[str]:
    return list(LANGUAGES)
