"""What the Haiku build runs: F5-TTS v1 Base, through audio.cpp.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: MIT

The package follows Subtitld's other audio.cpp add-ons (XTTS's and
audio-separator's Haiku builds, Qwen3-TTS); everything that is particular to
F5-TTS is here.
"""

ENV_PREFIX = 'F5_TTS'                # options arrive as F5_TTS_<KEY>, as f5_tts_addon.py reads them
MODEL_NAME = 'F5-TTS'

# audio.cpp: the family, its target in audio.cpp's CMakeLists (AUDIOCPP_MODELS),
# the task its session runs, and the options.
FAMILY = 'f5_tts'
CMAKE_MODEL = 'f5_tts'
TASK = 'tts'
LOAD_OPTIONS: dict[str, str] = {}

# Mel frames (93.75 a second) one pass of the model may hold, reference and
# speech together. audio.cpp's CPU graph keeps every intermediate tensor of
# that pass, so memory grows with it; audio.cpp's own CPU ceiling is 960
# frames. FRAME_BUDGET is what the add-on asks for (see README.md, "On
# Haiku", for what it costs): the reference may take half of it, and a
# longer line is spoken in several passes.
FRAME_BUDGET = 960
FRAMES_PER_SECOND = 24000 / 256

# What the model gives back: mono, 24 kHz.
SAMPLE_RATE = 24000

# Where the weights come from: downloaded into the host's model cache on the
# first line, the very files F5-TTS's own Python package downloads (the
# PyTorch build's F5TTS_v1_Base, and the Vocos vocoder it decodes with), at
# pinned revisions, checked by sha256. audio.cpp reads the safetensors
# checkpoint and the vocoder's PyTorch file as they are.
# (folder, file name there, repository, revision, path in the repository, bytes, sha256)
MODEL_REPO = 'SWivid/F5-TTS'
MODEL_REVISION = '84e5a410d9cead4de2f847e7c9369a6440bdfaca'
VOCOS_REPO = 'charactr/vocos-mel-24khz'
VOCOS_REVISION = '0feb3fdd929bcd6649e0e7c5a688cf7dd012ef21'
MODEL_DIRNAME = 'F5TTS_v1_Base'
VOCOS_DIRNAME = 'vocos-mel-24khz'
MODEL_FILES = (
    (MODEL_DIRNAME, 'model_1250000.safetensors', MODEL_REPO, MODEL_REVISION,
     'F5TTS_v1_Base/model_1250000.safetensors', 1348435761,
     '670900fd14e6c458b95da6e9ed317cdb20dbaf7a1c02ac06a05475a9d32b6a38'),
    (MODEL_DIRNAME, 'vocab.upstream.txt', MODEL_REPO, MODEL_REVISION, 'F5TTS_v1_Base/vocab.txt', 13800,
     '2a05f992e00af9b0bd3800a8d23e78d520dbd705284ed2eedb5f4bd29398fa3c'),
    (VOCOS_DIRNAME, 'pytorch_model.bin', VOCOS_REPO, VOCOS_REVISION, 'pytorch_model.bin', 54365991,
     '97ec976ad1fd67a33ab2682d29c0ac7df85234fae875aefcc5fb215681a91b2a'),
)
CHECKPOINT = 'model_1250000.safetensors'    # what audio.cpp loads, in MODEL_DIRNAME
UPSTREAM_VOCAB = 'vocab.upstream.txt'       # F5-TTS's vocab.txt as downloaded; audio.cpp reads the
VOCAB = 'vocab.txt'                         # vocab.txt that text.py writes from it, beside the checkpoint
VOCOS_FILE = 'pytorch_model.bin'            # in VOCOS_DIRNAME, given as f5_tts.vocos_path

# Memory, for the manifest (measured on Linux: 1.5-1.65 GB peak RSS for the
# whole add-on at FRAME_BUDGET, with tools/patches/0001; README.md "On Haiku").
RAM_GB = 2.0

# The weights' licences, in THIRD_PARTY_LICENSES/models/.
MODEL_LICENCE = 'CC-BY-NC-4.0.txt'
VOCOS_LICENCE = 'vocos-MIT.txt'
