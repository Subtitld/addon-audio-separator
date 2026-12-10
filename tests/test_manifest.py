"""manifest.json agrees with both builds: identity, version, settings, the Haiku model.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: MIT

One manifest serves every platform: python-audio-separator's build on Linux,
macOS and Windows (audio_separator_addon.py), and BS-RoFormer through
audio.cpp on Haiku (audio_separator_haiku/).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from audio_separator_haiku import ADDON_ID, __version__, engine, separate, spec
from audio_separator_haiku import __main__ as addon

REPO = Path(__file__).resolve().parents[1]
MANIFEST = json.loads((REPO / 'manifest.json').read_text(encoding='utf-8'))
FIELDS = {field['key']: field for field in MANIFEST['config_schema']['fields']}


def _wrapper_version() -> str:
    text = (REPO / 'audio_separator_addon.py').read_text(encoding='utf-8')
    return re.search(r"^VERSION = '([^']+)'", text, re.M).group(1)


def test_identity_and_version():
    assert MANIFEST['id'] == ADDON_ID
    assert MANIFEST['executable'] == f'bin/{ADDON_ID}-addon'
    assert MANIFEST['tasks'] == ['audio.separate']
    pyproject = (REPO / 'pyproject.toml').read_text(encoding='utf-8')
    assert re.search(r'^version = "([^"]+)"', pyproject, re.M).group(1) == __version__
    assert MANIFEST['version'] == __version__ == addon.ADDON_VERSION == _wrapper_version()
    assert re.fullmatch(r'\d\d\.\d{1,2}\.\d+', __version__)


def test_haiku_is_a_platform_on_haikuports_python():
    assert MANIFEST['platforms'] == ['linux', 'macos', 'windows', 'haiku']
    assert MANIFEST['haiku_packages'] == ['python3.14']


def test_the_settings_are_the_ones_both_builds_read():
    assert set(FIELDS) == {'model_filename', 'device', 'output_format'}
    # The Haiku build writes every format the setting offers.
    assert {option['value'] for option in FIELDS['output_format']['options']} == set(separate.FORMATS)
    assert FIELDS['output_format']['default'] == 'FLAC'


def test_the_haiku_model_entry_matches_the_spec():
    haiku = [m for m in MANIFEST['models'] if 'haiku' in (m.get('platforms') or [])]
    assert len(haiku) == 1
    model = haiku[0]
    assert model['id'] == spec.MODEL_FILE
    assert model['repo'] == spec.MODEL_REPO
    assert model['revision'] == spec.MODEL_REVISION
    assert model['size_mb'] == round(engine.MODEL_BYTES / 2**20)
    assert model['bundled'] is False and model['license'] == 'Apache-2.0'
    assert MANIFEST['disk_required_mb'] > model['size_mb']
    assert MANIFEST['ram_required_mb'] >= spec.RAM_GB * 1024
    # The other platforms' choices are left as they were.
    assert [m['id'] for m in MANIFEST['models'] if m is not model] == [
        o['value'] for o in FIELDS['model_filename']['options']]


def test_the_licence_files_are_committed():
    assert (REPO / 'THIRD_PARTY_LICENSES' / 'models' / spec.MODEL_LICENCE).is_file()
    assert (REPO / 'THIRD_PARTY_LICENSES' / 'models' / 'README.md').is_file()


def test_the_haiku_patches_are_all_there():
    import sys
    sys.path.insert(0, str(REPO / 'tools'))
    try:
        import build_native
        import assemble_licences  # noqa: F401
    finally:
        sys.path.remove(str(REPO / 'tools'))
    assert [p.name for p in build_native.platform_patches('haiku')] == list(build_native.HAIKU_PATCHES)
    build_native.check_haiku_patches()  # passes with all four
    real = build_native.platform_patches
    try:
        build_native.platform_patches = lambda platform: real(platform)[:3]
        with pytest.raises(SystemExit, match='0004-ggml-allocations-not-committed'):
            build_native.check_haiku_patches()
    finally:
        build_native.platform_patches = real
    assert assemble_licences.HAIKU_PATCHES == build_native.HAIKU_PATCHES


def test_the_spec_is_consistent():
    assert spec.TASK == 'sep' and spec.FAMILY == 'bs_roformer'
    assert spec.CHANNELS == 2 and spec.RATE == 44100
    assert 0 < spec.OVERLAP_SEC < spec.CHUNK_SEC / 2
    assert spec.MIN_PIECE_SEC < spec.CHUNK_SEC
    assert bool(spec.MODEL_FILES) and not spec.BUNDLED_WEIGHTS
    for _name, size, sha in spec.MODEL_FILES:
        assert size > 0 and re.fullmatch(r'[0-9a-f]{64}', sha)


def test_cpu_lists_parse():
    assert engine._cpu_list('0-3,8,10-11\n') == [0, 1, 2, 3, 8, 10, 11]
