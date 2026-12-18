# The model of the Haiku build

These notices are for the add-on's Haiku build (`f5_tts_haiku/`). On Linux,
macOS and Windows the add-on downloads the very same files through F5-TTS's
own Python package, under the same licences.

## The weights

The Haiku build downloads F5-TTS the first time a line is spoken; none of it
is in this archive. The files are F5-TTS's own, as published, unconverted
(audio.cpp reads them as they are), fetched at the revisions `spec.py` names
(in the add-on's source, `f5_tts_haiku/spec.py`) and checked against their
pinned sha256:

| File | What it is | Licence |
|------|------------|---------|
| `F5TTS_v1_Base/model_1250000.safetensors` (1.35 GB), from [SWivid/F5-TTS](https://huggingface.co/SWivid/F5-TTS) | F5-TTS v1 Base, the diffusion transformer | **CC BY-NC 4.0** ([CC-BY-NC-4.0.txt](CC-BY-NC-4.0.txt)): non-commercial use only |
| `F5TTS_v1_Base/vocab.txt` (14 kB), from the same repository | Its vocabulary: characters and pinyin syllables | CC BY-NC 4.0, with the weights |
| `pytorch_model.bin` (54 MB), from [charactr/vocos-mel-24khz](https://huggingface.co/charactr/vocos-mel-24khz) | The Vocos vocoder that turns the model's mel spectrogram into sound | MIT ([vocos-MIT.txt](vocos-MIT.txt)) |

Beside the checkpoint the add-on writes a `vocab.txt` of its own for
audio.cpp: F5-TTS's vocabulary, token for token on the same lines, with
each pinyin syllable spelled as one private-use character (see
`f5_tts_haiku/text.py`).

What F5-TTS speaks is the model's output; the authors publish the weights
for non-commercial use, and research.
