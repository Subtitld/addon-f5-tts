"""F5-TTS add-on for Subtitld: its Haiku build.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: MIT

On Linux, macOS and Windows the add-on is f5_tts_addon.py, frozen with
F5-TTS and PyTorch. Haiku has no PyTorch, so there the add-on is this
package: F5-TTS v1 Base run by audio.cpp, on HaikuPorts' Python
(tools/build_haiku.py). It also runs from source anywhere audio.cpp is built
(`python -m f5_tts_haiku`), which is how it is tested.
"""

__version__ = '26.12.2'
ADDON_ID = 'f5-tts'
PROTOCOL_VERSION = 1
