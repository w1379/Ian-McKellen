"""Reproduce the two lengths of The Iron Ring. Run from a clean working copy."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
BLENDER = os.getenv('BLENDER_BIN') or os.getenv('BLENDER') or 'blender'
SET = ROOT / 'film' / 'masters' / 'Project'
ENV = dict(os.environ, PYTHONUTF8='1', BLENDER_BIN=BLENDER, OPENBLAS_NUM_THREADS='2', OMP_NUM_THREADS='2')


def call(*args):
    print('+', *args, flush=True)
    subprocess.run([str(v) for v in args], check=True, cwd=ROOT, env=ENV)


def python(script, *args):
    call(sys.executable, '-u', script, *args)


def blender(scene, script, *args):
    call(BLENDER, '-b', '--factory-startup', '--disable-autoexec', '--python-exit-code', '1',
         scene, '-P', 'film/press/' + script, '--', *args)


def check():
    if sys.version_info[:2] != (3, 12):
        print('Reference interpreter: CPython 3.12')
    for tool in ('git', BLENDER, 'ffmpeg', 'ffprobe'):
        if not shutil.which(tool):
            raise SystemExit('Missing executable: ' + tool)
    print(subprocess.check_output([BLENDER, '--version']).decode('utf8', 'replace').splitlines()[0])
    for option, names in {
        '-filters': ['ass', 'zscale', 'loudnorm', 'hstack', 'overlay'],
        '-encoders': ['prores_ks', 'libx264', 'aac', 'mov_text', 'libvo_amrwbenc', 'mjpeg'],
        '-decoders': ['amrwb', 'prores', 'png']
    }.items():
        lines = subprocess.check_output(['ffmpeg','-hide_banner',option]).decode('utf8','replace')
        missing = [n for n in names if not re.search(r'(?m)^\s*\S+\s+' + re.escape(n) + r'\s', lines)]
        if missing:
            raise SystemExit('FFmpeg ' + option + ' missing ' + ', '.join(missing))
    import moderngl, OpenEXR, PyOpenColorIO, numpy, soundfile, pyloudnorm
    context = moderngl.create_standalone_context(require=430)
    print('OpenGL', context.version_code, context.info['GL_RENDERER'])
    context.release()
    manifest = json.loads((ROOT/'docs/inputs.json').read_text('utf-8'))
    for path, meta in manifest.items():
        with (ROOT/path).open('rb') as stream:
            if hashlib.file_digest(stream,'sha256').hexdigest() != meta['sha256']:
                raise SystemExit('Input changed or incomplete: ' + path)
    print(len(manifest), 'binary inputs verified')
    call(BLENDER, '-b', '--factory-startup', '--disable-autoexec', '--python-exit-code', '1',
         '--python-expr', 'import bpy; p=bpy.context.preferences.addons["cycles"].preferences; '
         'p.compute_device_type="OPTIX"; p.refresh_devices(); '
         'd=[g.name for g in p.devices if g.type=="OPTIX"]; print("OptiX",d); '
         'assert d, "The film pipeline requires an OptiX device"')


def inputs():
    python('tools/skies.py')
    python('tools/sets.py')


def head():
    python('build.py', 'model', '--blender', BLENDER)


def preview():
    python('film/src/rebuild.py', 'sets', 'smoke')


def feature():
    python('film/src/rebuild.py', 'render', 'printout', 'edit', 'verify')


def editions():
    blender(SET/'01_Erik.blend', 'clay.py')
    python('film/press/editions.py')
    python('film/press/verify.py')


def covers():
    blender('deliver/Magneto.blend','portraits.py','Sovereign','Portico')
    blender('deliver/Sculpt.blend','portraits.py','22_Foundry','--clay','--width','1360','--samples','96')
    python('film/press/covers.py')


def portraits():
    blender('deliver/Magneto.blend','portraits.py','16_Wry','17_Regard','18_Still','19_Wrath',
            '20_Above','21_Joy','22_Foundry')


STEPS = dict(check=check, inputs=inputs, head=head, preview=preview, feature=feature,
             editions=editions, covers=covers, portraits=portraits)
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('steps', choices=[*STEPS,'all'], nargs='+', help='Only inputs and all access external sources.')
    args = parser.parse_args()
    if 'all' in args.steps and args.steps != ['all']:
        parser.error('Use all on its own.')
    for step in STEPS if args.steps == ['all'] else args.steps:
        print('===', step, '===', flush=True)
        STEPS[step]()
