"""Install the Haiku build's zip with Subtitld's own installer, then separate through its AddonManager.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: MIT

The path a user's click takes, short of the window: Subtitld's installer
unpacks the archive, its AddonManager discovers the add-on and spawns it, and
its separator provider sends a separation (as the music/voice balance does).
Run it with Subtitld's own interpreter, in scratch folders so the real
installation is not touched:

    XDG_DATA_HOME=$T/data XDG_CONFIG_HOME=$T/config XDG_CACHE_HOME=$T/cache \\
    SUBTITLD_MODELS_DIR=~/.cache/subtitld/models QT_QPA_PLATFORM=offscreen \\
    ~/Projetos/subtitld/.venv/bin/python tools/host_e2e.py ZIP VIDEO

On Haiku, ZIP is what tools/build_haiku.py made. Elsewhere, for a test of the
package from source, make it with `tools/build_haiku.py --any-platform` and
pass `--python` with an interpreter of this system: the launcher's Haiku
Python is swapped for it in a copy of the zip.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path


def _with_python(archive: Path, python: str, folder: Path) -> Path:
    """A copy of `archive` whose launcher runs `python` instead of HaikuPorts' one."""
    copy = folder / archive.name
    with zipfile.ZipFile(archive) as source, zipfile.ZipFile(copy, 'w', zipfile.ZIP_DEFLATED) as target:
        for info in source.infolist():
            data = source.read(info)
            if info.filename.startswith('bin/') and info.filename.endswith('-addon'):
                data = re.sub(rb'/boot/system/bin/python3\.\d+', python.encode(), data)
            target.writestr(info, data)
    return copy


def _channels(path: str) -> tuple[str, int, int]:
    out = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'stream=codec_name,sample_rate,channels',
                          '-of', 'csv=p=0', path], capture_output=True, text=True, check=True).stdout
    codec, rate, channels = out.strip().split(',')
    return codec, int(rate), int(channels)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('zip', type=Path)
    parser.add_argument('video', type=Path)
    parser.add_argument('--python', help="this system's interpreter for the launcher (off Haiku)")
    parser.add_argument('--subtitld', type=Path, default=Path.home() / 'Projetos' / 'subtitld')
    args = parser.parse_args()

    sys.path.insert(0, str(args.subtitld / 'src'))
    from PySide6.QtCore import QCoreApplication

    app = QCoreApplication([])
    from subtitld.modules.addons import installer
    from subtitld.modules.addons.manager import get_manager

    with tempfile.TemporaryDirectory() as scratch:
        archive = _with_python(args.zip, args.python, Path(scratch)) if args.python else args.zip
        addon_id = installer.install_from_zip(archive)
    print('installed', addon_id)
    manager = get_manager()
    manager.discover()
    provider = manager.get(addon_id)
    assert provider is not None, 'not discovered'
    print('provider', type(provider).__name__)

    def run_until(done, timeout):
        deadline = time.monotonic() + timeout
        while not done() and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.01)
        app.processEvents()
        assert done(), 'timed out'

    outcome: dict = {'progress': []}
    provider.progress.connect(lambda value, message: outcome['progress'].append((value, message)))
    provider.separation_ready.connect(lambda source, vocals, background:
                                      outcome.setdefault('result', (vocals, background)))
    provider.separation_error.connect(lambda source, message: outcome.setdefault('error', message))
    out = Path(tempfile.mkdtemp(prefix='separated-'))
    started = time.monotonic()
    provider.separate(str(args.video), str(out), {})
    run_until(lambda: 'result' in outcome or 'error' in outcome, 4 * 3600)
    took = time.monotonic() - started
    manager.shutdown_all()
    if 'error' in outcome:
        print('separate: error', outcome['error'])
        return 1
    vocals, background = outcome['result']
    print(f'separate: {len(outcome["progress"])} progress updates, done in {took:.1f}s')
    for kind, path in (('vocals', vocals), ('background', background)):
        codec, rate, channels = _channels(path)
        print(f'  {kind}: {path} ({Path(path).stat().st_size / 1e6:.1f} MB, {codec}, {rate} Hz, {channels} ch)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
