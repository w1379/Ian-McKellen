"""Build the two film inputs from fixed public revisions. No rendering."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / 'work' / 'upstream'
RECEIPTS = ROOT / 'work' / 'sets'
SOURCES = {
    'city': ('Edinburgh-Through-the-Lens', '1bc516634d71f6487d7174be3d831fadf5babc07',
             'Waverley Bridge - Prints.blend', 'Waverley.blend'),
    'orbit': ('Devourer', '60f91b6d75d243fd0a328366be8029c63b0df574',
              'Devourer.blend', 'Devourer.blend'),
}
ENV = dict(os.environ, PYTHONUTF8='1', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
for var in ('DEV_BLEND', 'DEV_BASE_ONLY', 'DEV_UNPACKED'):
    ENV.pop(var, None)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def run(path, *args):
    print('+', path.name, *args, flush=True)
    subprocess.run(args, cwd=path, env=ENV, check=True)


def checkout(repo, commit):
    path = UPSTREAM / repo
    if path.resolve() != path:
        raise SystemExit(f'Redirected project directory: {path}')
    if not path.exists():
        path.mkdir(parents=True)
        run(path, 'git', 'init', '-q')
    if not (path / '.git').is_dir():
        raise SystemExit(f'Please move aside this unrelated directory: {path}')

    def git(*args):
        return subprocess.check_output(['git', *args], cwd=path, text=True).strip()

    if git('status', '--porcelain'):
        raise SystemExit(f'Local changes preserved in {path}. Move them aside before rebuilding.')
    # An empty repo may remain if the initial fetch was interrupted.
    if not git('rev-parse', '--revs-only', 'HEAD'):
        url = f'https://github.com/w1379/{repo}.git'
        run(path, 'git', 'fetch', '--no-tags', '--depth=1', url, commit)
        run(path, 'git', 'checkout', '--detach', commit)
    if git('rev-parse', 'HEAD') != commit or git('status', '--porcelain'):
        raise SystemExit(f'Expected a clean {commit} in {path}. Preserve your copy elsewhere.')
    return path


def city(path, output):
    # Make shared parent folders before the upstream threaded downloader starts.
    manifest = json.loads((path / 'manifests/materials.json').read_text('utf-8'))
    for asset in manifest['assets']:
        for entry in asset['files']:
            folder = (path / entry['path']).parent
            if folder.resolve() != folder or not folder.is_relative_to(path / 'materials'):
                raise SystemExit(f'Redirected material directory: {folder}')
            folder.mkdir(parents=True, exist_ok=True)
    run(path, sys.executable, 'tools/assets.py', 'fetch')
    if output.exists():
        run(path, sys.executable, 'tools/build.py', 'check', '--project', 'prints')
    else:
        run(path, sys.executable, 'tools/build.py', 'prepare', '--jobs', '2')
        run(path, sys.executable, 'tools/build.py', 'prints')


def orbit(path, output):
    star = path / 'textures' / 'NASA_Deep_Star_Maps_8k.exr'
    run(path, sys.executable, 'tools/prepare.py', *(['--check'] if star.exists() else []))
    blender = [ENV['BLENDER'], '-b', '--factory-startup', '--disable-autoexec',
               '--python-exit-code', '5', '-t', '6']
    if not output.exists():
        run(path, *blender, '-P', 'source/build.py')
    run(path, *blender, output, '--python-expr', """
import bpy
d = bpy.data
scene = d.scenes['01  |  Photographs']
assert scene.objects['01  |  The Captive Earth'].type == 'CAMERA'
# Two generated atlases have packed bytes but no external filepath.
images = [i for i in d.images if i.source == 'FILE']
assert len(images) >= 45 and all(i.packed_file for i in images)
assert not d.libraries
print('REOPEN', scene.name, len(scene.objects), 'objects,', len(images), 'packed images')
""")


def build(key, check_only):
    repo, commit, product, name = SOURCES[key]
    dest = ROOT / 'inputs' / name
    receipt = RECEIPTS / (key + '.json')
    if dest.resolve() != dest or receipt.resolve() != receipt:
        raise SystemExit('Redirected output or receipt path.')
    if dest.exists():
        meta = json.loads(receipt.read_text('utf-8')) if receipt.is_file() else {}
        if meta.get('commit') != commit or meta.get('sha256') != digest(dest):
            raise SystemExit(f'Unrecognised or modified input preserved. Move aside {dest}.')
        print('Verified', name, meta['sha256'], flush=True)
        return
    if check_only:
        raise SystemExit(f'Missing {name}. Run tools/sets.py without --check first.')
    path = checkout(repo, commit)
    source = path / product
    if source.resolve() != source:
        raise SystemExit(f'Redirected source path: {source}')
    (city if key == 'city' else orbit)(path, source)
    dest.parent.mkdir(exist_ok=True)
    RECEIPTS.mkdir(parents=True, exist_ok=True)
    meta = dict(repo=repo, commit=commit, file=name, sha256=digest(source))
    with TemporaryDirectory(dir=dest.parent) as tmp:
        copy = Path(tmp) / name
        shutil.copyfile(source, copy)
        if digest(copy) != meta['sha256']:
            raise SystemExit(f'Copy failed verification: {name}')
        # Never overwrite an existing or concurrently created scene.
        if os.name == 'nt':
            os.rename(copy, dest)
        else:
            os.link(copy, dest)
    receipt.write_text(json.dumps(meta, indent=2) + '\n', encoding='utf-8')
    print('Ready', name, meta['sha256'], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--only', choices=SOURCES, help='Build a single set.')
    parser.add_argument('--check', action='store_true', help='Check installed inputs offline.')
    args = parser.parse_args()
    ENV['BLENDER'] = os.getenv('BLENDER_BIN') or os.getenv('BLENDER') or 'blender'
    for key in [args.only] if args.only else SOURCES:
        build(key, args.check)


if __name__ == '__main__':
    main()
