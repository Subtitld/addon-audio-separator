"""Run the built add-on as Subtitld does, and have it separate a short video.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: MIT

    python tools/smoke_test.py dist/audio-separator-addon/audio-separator-addon

Needs ffmpeg on PATH. Downloads the default model (67 MB) unless
AUDIO_SEPARATOR_MODEL_DIR has it. Exits 0 when the voice and the background
come back at 48 kHz, one channel and two, as long as the video and not
silent, and an error comes back with its code and message where the host
reads them.
"""

from __future__ import annotations

import array
import json
import os
import subprocess
import sys
import tempfile
import threading
import wave
from pathlib import Path

SECONDS = 8
TIMEOUT = 600       # a runner's first model load and download take their time


def make_video(path: Path) -> None:
    """A tone over noise under a black picture: something for both files."""
    subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-y',
                    '-f', 'lavfi', '-i', f'sine=frequency=330:duration={SECONDS}',
                    '-f', 'lavfi', '-i', f'anoisesrc=color=pink:amplitude=0.2:duration={SECONDS}',
                    '-f', 'lavfi', '-i', f'color=c=black:s=64x64:r=10:d={SECONDS}',
                    '-filter_complex', '[0:a][1:a]amix=inputs=2:normalize=0,aformat=channel_layouts=stereo[a]',
                    '-map', '[a]', '-map', '2:v', '-c:v', 'mpeg4', '-ar', '48000', str(path)], check=True)


def check_sound(path: str, channels: int, silent_ok: bool) -> None:
    with wave.open(path) as sound:
        assert sound.getframerate() == 48000, (path, sound.getframerate())
        assert sound.getnchannels() == channels, (path, sound.getnchannels())
        seconds = sound.getnframes() / 48000
        assert abs(seconds - SECONDS) < 0.5, (path, seconds)
        assert sound.getsampwidth() == 2, (path, sound.getsampwidth())
        peak = max(map(abs, array.array('h', sound.readframes(sound.getnframes()))))
    print(f'{os.path.basename(path)}: {seconds:.2f} s, {channels} channel(s), peak {peak}')
    assert silent_ok or peak > 100, f'{path} is silent'


def main() -> int:
    work = Path(tempfile.mkdtemp(prefix='audio-separator-smoke-'))
    env = dict(os.environ)
    env.setdefault('AUDIO_SEPARATOR_MODEL_DIR', str(work / 'models'))
    # A name of the kind videos have: spaces, brackets, letters not ASCII.
    video = work / 'Vídeo： short [x].mkv'
    make_video(video)
    out = work / 'saída：'        # back in the answer: its text has to be UTF-8 too
    log = open(work / 'log.txt', 'wb')
    proc = subprocess.Popen([sys.argv[1]], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, env=env)
    timer = threading.Timer(TIMEOUT, proc.kill)
    timer.start()

    def send(frame: dict) -> None:
        proc.stdin.write((json.dumps(frame, ensure_ascii=False) + '\n').encode('utf-8'))
        proc.stdin.flush()

    def answer(rid: str) -> dict:
        """The frame that ends request `rid`."""
        for line in proc.stdout:
            frame = json.loads(line)
            print(str(frame)[:300], flush=True)
            if frame.get('id') == rid and frame['type'] in ('result', 'error'):
                return frame
            if frame.get('id') == rid and frame['type'] == 'progress':
                assert 0 <= frame['value'] <= 1, frame
        raise AssertionError(f'the add-on ended (exit code {proc.wait()}) with no answer')

    try:
        hello = json.loads(proc.stdout.readline() or '{}')
        assert hello.get('type') == 'hello' and hello.get('addon') == 'audio-separator', hello
        assert any(c.get('task') == 'audio.separate' for c in hello.get('capabilities') or []), hello
        send({'type': 'ready'})
        send({'id': 'missing', 'type': 'audio.separate',
              'params': {'input_path': str(work / 'none.mkv'), 'output_dir': str(out)}})
        error = answer('missing')
        assert (error['type'], error.get('code')) == ('error', 'bad_params') and error.get('message'), error
        send({'id': 'one', 'type': 'audio.separate',
              'params': {'input_path': str(video), 'output_dir': str(out),
                         'options': {'output_format': 'WAV'}}})
        result = answer('one')
        assert result['type'] == 'result', result
        check_sound(result['data']['vocals'], 1, silent_ok=True)       # nobody speaks in it
        check_sound(result['data']['background'], 2, silent_ok=False)
    except BaseException:
        log.flush()
        print('--- the add-on\'s log\n' + (work / 'log.txt').read_text('utf-8', 'replace')[-6000:])
        raise
    finally:
        timer.cancel()
        proc.kill()
        proc.wait()
        log.close()
    print('OK')
    return 0


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.exit(main())
