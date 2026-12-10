# audio-separator add-on for Subtitld

High-quality vocal/music separation backed by
[python-audio-separator](https://github.com/nomadkaraoke/python-audio-separator)
(MIT). Drop-in alternative to Subtitld's built-in `ffmpeg-separator`
("ffmpeg (fast)") which uses the stereo mid/side trick: this add-on
trades a few seconds of inference per minute and a one-shot model
download (~50–500 MB) for substantially cleaner vocal isolation.

## When to install

The built-in ffmpeg separator is plenty when:

- the source already has a clean stereo mix (vocals dead-center),
- you only need a rough vocal-vs-music split for transcription
  preview, or
- you don't want a multi-hundred-MB model download.

Switch to this add-on when:

- the built-in lets through too much music (kick / bass / strings
  panned to center bleed into "vocals" with the mid/side trick), or
- the built-in pulls non-vocal content out the sides (panned
  backing vocals leak into "background"), or
- you're producing release-quality dubs and want the cleanest
  source for `voice_ref_audio` extraction.

## Models

Selected via the addon's config panel (Global tab → Audio separator
→ Configure):

| Model                                               | Size  | Notes                                                              |
| --------------------------------------------------- | ----- | ------------------------------------------------------------------ |
| `UVR-MDX-NET-Inst_HQ_3.onnx` (default)              | ~64 MB | Fast, balanced 2-stem (vocals / instrumental). Good first pick.    |
| `UVR_MDXNET_KARA_2.onnx`                            | ~64 MB | Tuned to split *main* vocals from backing vocals.                  |
| `model_bs_roformer_ep_317_sdr_12.9755.ckpt`         | ~396 MB | Top-quality 2-stem, SDR 12.98. Slower; pick when quality matters. |
| `htdemucs_ft.yaml`                                  | ~320 MB | Demucs fine-tuned 4-stem (vocals/drums/bass/other). 4-stem mode is internally collapsed back to 2 — vocals + mixed-instrumental — to match the host contract. |

Models live in
`~/.cache/subtitld/addons/audio-separator/models/`
(or platform equivalent) and are downloaded on first use.
`AUDIO_SEPARATOR_MODEL_DIR=...` overrides the location.

## On Haiku

Haiku has no PyTorch, so there the add-on is a different build with one
model: **BS-RoFormer** (ep368, 8-bit, ~165 MB), run by
[audio.cpp](https://github.com/0xShug0/audio.cpp) on the CPU, on HaikuPorts'
Python 3.14 (`audio_separator_haiku/`). It splits the voice from everything
else, like the 2-stem models above.

- **Separation model**: whichever model is chosen, the Haiku build separates
  with BS-RoFormer, and says so in the add-on's log. The choices stay as they
  are for the other platforms.
- **Inference device**: ignored; audio.cpp runs on the CPU.
- **Output format**: FLAC, WAV or MP3, as elsewhere.

The model downloads on the first separation from
[audio-cpp/audio.cpp-gguf](https://huggingface.co/audio-cpp/audio.cpp-gguf)
at a pinned revision, checked by sha256, into Subtitld's model cache
(`<models>/audio-separator/BS-RoFormer-ep368-GGUF/`). It is listed there
under Apache-2.0; see `THIRD_PARTY_LICENSES/models/README.md`.

It is **slow**: BS-RoFormer on a CPU takes many times as long as the sound
plays. On an Intel Core i7-13700T (8 threads, the computer busy with other
work) a 3-minute film excerpt took 66 minutes, with at most 2.8 GB of memory.
To keep that within reach, audio.cpp runs it with 2 overlapping windows
instead of its default 4 (a third of the time; the voice matched the
default's to a waveform cosine of 0.99994 on a film excerpt).

The sound goes through in 30-second pieces (a cancel stops between two of
them), so memory stays the same whatever the length of the video: about
2.8 GB, most of it the model's working memory for one 8-second window, plus
the weights widened to 32 bits (680 MB). audio.cpp has no setting to make
that smaller; a Haiku computer needs about 3 GB free.

## Building

The Linux, macOS and Windows zips are built by the release workflow:

```bash
pip install pyinstaller
pip install torch --extra-index-url https://download.pytorch.org/whl/cpu
pip install "audio-separator[cpu]>=0.17,<1.0" platformdirs
pyinstaller audio-separator-addon.spec --distpath dist/
cd dist/audio-separator-addon
zip -r ../audio-separator-26.12.1-linux-x86_64.zip . ../../manifest.json ../../LICENSE ../../README.md
```

The Haiku zip is built on Haiku and attached to the release by hand:

```bash
python3.14 tools/build_native.py   # audio.cpp, with tools/patches/haiku/0001-0004
python3.14 tools/build_haiku.py    # audio-separator-26.12.1-haiku-x86_64.zip
```

Its tests run anywhere audio.cpp builds (`python tools/build_native.py`,
then `python -m pytest`, with ffmpeg on PATH).

## Output contract

The host (`AddonAudioSeparatorProvider`) expects a single result
frame:

```json
{"vocals": "<path>", "background": "<path>"}
```

For 4-stem Demucs the wrapper mixes drums/bass/other together with
ffmpeg's `amix` filter so callers always see one `background` file.

Both stems are post-normalized to **48 kHz** before the result frame
fires (the host's `audioengine.load_audio` raises `Sample rate mismatch`
on anything else). Channel layout is split by stem:

- **background**: stereo. MDX/UVR/Demucs models natively emit 44.1 kHz
  stereo and the spatial information (drum spread, instrument panning,
  ambience) is musically meaningful. The host's stem playback path
  (`Clip` and the bounce mixer) is already stereo-aware.
- **vocals**: mono. Speech is functionally mono and the dubbing
  pipeline's clone-reference extraction expects a single-channel
  signal.

MDX/UVR/Roformer models natively emit 44.1 kHz, so the resample is
unconditional — cheap with ffmpeg's short-circuit when rates already
match.

## License

Wrapper code: MIT. python-audio-separator: MIT. Individual model
weights have their own licenses — check each model's card on
HuggingFace before commercial use.

Haiku build: audio.cpp is Apache-2.0, with ggml, cJSON and libyaml (MIT)
compiled in; the BS-RoFormer weights are listed under Apache-2.0. The notices
ship in the Haiku zip's `THIRD_PARTY_LICENSES/`.
