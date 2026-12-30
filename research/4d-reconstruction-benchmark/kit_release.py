"""Build the branded spectator pack from fitted public replays, without publishing it."""

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from kit_boards import prepare, read
from kit_clock import validate_clock

HERE = Path(__file__).resolve().parent


def assemble(manifest, source, details, ticks, mesh, logo, credits, out):
    if out.exists() or out.is_symlink() or out.resolve().is_relative_to(source.resolve()):
        raise ValueError('Choose a fresh output directory outside the source pack')
    data = read(manifest)
    scenes = {f'{mid}/{i}.json' for mid, record in data['matches'].items() for i in range(1, len(record['starts']) + 1)}
    clocks = read(ticks)
    if not scenes or not isinstance(clocks, dict) or set(clocks) != scenes:
        raise ValueError('Clock coverage does not match the replay manifest')
    if not credits.read_bytes().strip():
        raise ValueError('Missing asset credits')
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        staging = Path(temp)
        result = staging / 'release'
        pack = result / 'pack'
        prepare(manifest, source, details, pack)
        for key in sorted(scenes):
            path = pack / key
            clip = read(path)
            clip['scoreboard'] = validate_clock(clocks[key], len(clip['frames']))
            path.write_text(json.dumps(clip, ensure_ascii=False, separators=(',', ':'), allow_nan=False))
        (result / 'mesh').symlink_to(mesh.resolve(strict=True), target_is_directory=True)
        env = {
            **os.environ,
            'KIT_CREDITS': str(credits.resolve(strict=True)),
            'KIT_TOURNAMENT_LOGO': str(logo.resolve(strict=True)),
            'KIT_HALL': '1',
        }
        env.pop('R', None)
        subprocess.run(['node', str(HERE / 'kit_bundle.cjs')], cwd=result, env=env, check=True)
        (result / 'mesh').unlink()
        expected = scenes | {'engine.js', 'credits.txt'}
        if {f.relative_to(pack).as_posix() for f in pack.rglob('*') if f.is_file()} != expected:
            raise ValueError('Unexpected public files')
        digest = hashlib.sha256()
        for name in sorted(expected):
            digest.update(name.encode())
            digest.update(hashlib.sha256((pack / name).read_bytes()).digest())
        public = {'name': 'replays-' + digest.hexdigest()[:20], 'matches': data['matches']}
        (result / 'replay-pack.json').write_text(json.dumps(public, separators=(',', ':'), allow_nan=False))
        result.rename(out)
    return public


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('manifest', 'source', 'details', 'ticks', 'mesh', 'logo', 'credits', 'out'):
        parser.add_argument('--' + key, type=Path, required=True)
    print(assemble(**vars(parser.parse_args()))['name'])
