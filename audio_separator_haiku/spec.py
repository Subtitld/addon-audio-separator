"""What the Haiku build runs: BS-RoFormer, through audio.cpp.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: MIT

The package is adapted from Subtitld's audio.cpp separator add-ons (HTDemucs,
RNNoise, ...), where everything that differs between them is here.
"""

ENV_PREFIX = 'AUDIO_SEPARATOR'       # options arrive as AUDIO_SEPARATOR_<KEY>
MODEL_NAME = 'BS-RoFormer'

# audio.cpp: the family, the task its session runs, and the load options.
FAMILY = 'bs_roformer'
CMAKE_MODEL = 'roformer'            # its target in audio.cpp's CMakeLists (AUDIOCPP_MODELS)
TASK = 'sep'
LOAD_OPTIONS: dict[str, str] = {}
# The session's options. BS-RoFormer has two (model_specs/bs_roformer.json):
# weight_type, left at audio.cpp's CPU default (the weights widened to 32-bit
# floats: faster on the CPU than its 8-bit ones, 20 s of film in 182 s against
# 258 s at num_overlap 1), and num_overlap, how many overlapping 8 s windows cover each stretch.
# audio.cpp's default, 4, is what the checkpoint was validated with, but on
# the CPU it takes about 60 times as long as the sound plays; 2 takes a third
# of that, and its voice matched 4's to a waveform cosine of 0.99994 on a film
# excerpt (1 is faster again, at 0.9987, with no crossfade between windows).
# It has no option to cap its ggml arenas: they are sized for one 8 s window,
# whatever the length of the piece (see README.md for the memory measured).
SESSION_OPTIONS: dict[str, str] = {'bs_roformer.num_overlap': '2'}

# What the model takes and gives back. BS-RoFormer ep368 takes a 44.1 kHz
# stereo mix and gives `vocals` and `instrumental` (the mix minus the vocals);
# the add-on keeps `vocals` and takes the rest of the mix as the background.
RATE = 44100
CHANNELS = 2
OUTPUT = 'vocals'                    # the named audio output; None for the session's single output

# The mix goes through in pieces of CHUNK_SEC, each overlapping the one before
# by OVERLAP_SEC, crossfaded: progress, a cancel between pieces, and memory
# that stays the same for a two-hour film. audio.cpp has no way to stop a
# piece once it runs, so a piece is short enough that a cancel waits minutes,
# not an hour; audio.cpp also pads each piece with 4 s of its own sound,
# mirrored, at both ends (num_overlap 2), which a longer piece wastes less on.
CHUNK_SEC = 30.0
OVERLAP_SEC = 1.0

# How many frames the model's output lags its input; the add-on shifts it back
# so that the mix minus the voice leaves no echo of it in the background.
DELAY_FRAMES = 0

# The shortest piece the model takes; a shorter one (the end of a video, or a
# short clip) gets silence after it, which is cut off again. One of the
# model's 8 s windows.
MIN_PIECE_SEC = 8.0

# Where the weights come from: downloaded into the host's model cache on the
# first separation, from audio.cpp's model repository at a pinned revision,
# checked by sha256. (path in the repository, bytes, sha256)
MODEL_REPO = 'audio-cpp/audio.cpp-gguf'
MODEL_REVISION = '260c7cdefe0c7508190235869deae079782dd5e4'
MODEL_DIRNAME = 'BS-RoFormer-ep368-GGUF'
MODEL_FILES = (
    ('BS-RoFormer-ep368-GGUF/bs-roformer-ep368-q8_0.gguf', 172533760,
     'c3d3fc0ebf20a21f6dec38df66f919c892efed680dd006de367ec462611200bc'),
)
MODEL_FILE = 'bs-roformer-ep368-q8_0.gguf'    # what audio.cpp loads, in that folder

# Weights in the archive instead (tools/build_native.py copies them from the
# audio.cpp tree): None here.
BUNDLED_WEIGHTS = None              # (folder, file) under assets/framework/audio_utilities
BUNDLED_SHA256 = None

# Memory and speed, for the messages.
RAM_GB = 3.0

# The weights' licence, in THIRD_PARTY_LICENSES/models/.
MODEL_LICENCE = 'Apache-2.0.txt'
