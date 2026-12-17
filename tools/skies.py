"""Verify or fetch just the two CC0 sky maps, independent of the upstream sets."""
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen
import argparse
import hashlib
import os
import time

DEST = Path(__file__).resolve().parents[1] / 'film' / 'assets' / 'sky'
ORIGIN = 'https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/8k/'
SKIES = {
    'citrus_orchard_road_puresky_8k.hdr': (67339351, 'd6a88bb8c31d8f0e99033b8a2ca5b93a20ac7491eae7064edd00c22f2b348ac3'),
    'industrial_sunset_puresky_8k.hdr': (58782680, 'bbc9ac6d2bc103ad7f4b3db6e7736717e0f9c6dc9af3300c2e4fdda9b7a247e8'),
}

def valid(path, size, expected):
    if not path.is_file() or path.stat().st_size != size:
        return False
    with path.open('rb') as src:
        return hashlib.file_digest(src, 'sha256').hexdigest() == expected

def prepare(name, size, expected, offline):
    dest = DEST / name
    if valid(dest, size, expected):
        print('Verified', name)
        return
    if dest.exists() or offline:
        raise SystemExit(f'Missing or different bytes at {dest}. Preserve local edits elsewhere, then rerun without --check.')
    url = ORIGIN + name
    print('Fetching', url, flush=True)
    with TemporaryDirectory(dir=DEST) as scratch:
        temp = Path(scratch) / name
        for attempt in range(3):
            try:
                with urlopen(Request(url, headers={'User-Agent':'Iron-Ring/1.0 (Blender scene build)'}), timeout=90) as remote, temp.open('wb') as out:
                    if not remote.url.startswith('https://'):
                        raise ValueError('Insecure redirect')
                    while chunk := remote.read(2**18):
                        if out.tell() + len(chunk) > size:
                            raise ValueError('Unexpected size for ' + name)
                        out.write(chunk)
                if not valid(temp, size, expected):
                    raise OSError('Download failed SHA-256: ' + name)
                break
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(2**attempt)
        if os.name == 'nt':
            os.rename(temp, dest)
        else:
            os.link(temp, dest)
    print('Verified', name, flush=True)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Only check local inputs')
    opts = parser.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    for key, spec in SKIES.items():
        prepare(key, *spec, opts.check)
