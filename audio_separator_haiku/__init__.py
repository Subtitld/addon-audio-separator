"""audio-separator add-on for Subtitld: its Haiku build.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: MIT

On Linux, macOS and Windows the add-on is audio_separator_addon.py, frozen
with python-audio-separator and PyTorch. Haiku has no PyTorch, so there the
add-on is this package: BS-RoFormer run by audio.cpp, on HaikuPorts' Python
(tools/build_haiku.py). It also runs from source anywhere audio.cpp is built
(`python -m audio_separator_haiku`), which is how it is tested.
"""

__version__ = '26.12.1'
ADDON_ID = 'audio-separator'
PROTOCOL_VERSION = 1
