# The model of the Haiku build

These notices are for the add-on's Haiku build (`audio_separator_haiku/`).
On Linux, macOS and Windows the add-on is python-audio-separator, and each
model it downloads has its own licence (see the model's card).

The Haiku build downloads BS-RoFormer the first time a video is separated;
none of it is in this archive. It is the Band-Split RoFormer vocal separation
checkpoint `model_bs_roformer_ep_368_sdr_12.9628.ckpt`, as python-audio-separator
distributes it, converted to GGUF with its weights in 8 bits (Q8_0) by the
audio.cpp project and published in
[audio-cpp/audio.cpp-gguf](https://huggingface.co/audio-cpp/audio.cpp-gguf),
which lists it under the Apache License 2.0 ([Apache-2.0.txt](Apache-2.0.txt)).
audio.cpp's model licence reference
([docs/model_licenses.md](https://github.com/0xShug0/audio.cpp/blob/v0.9.5/docs/model_licenses.md))
notes that where the ep368 checkpoint comes from is not documented, and leaves
commercial use marked as unclear. It is fetched at the revision
`spec.MODEL_REVISION` names (in the add-on's source,
`audio_separator_haiku/spec.py`) and checked against its pinned sha256.

| File | What it is | When it downloads |
|------|------------|-------------------|
| `BS-RoFormer-ep368-GGUF/bs-roformer-ep368-q8_0.gguf` (173 MB) | BS-RoFormer ep368 in 8 bits, with its configuration: separates the vocals of a 44.1 kHz stereo mix; the rest is the mix minus the vocals | The first separation |
