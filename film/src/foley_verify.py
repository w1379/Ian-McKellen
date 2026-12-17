"""Read-back test for the 48 kHz effects print. Run from any working directory."""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from foley_dsp import (FLOAT, RATE, ROOT, STEMS, frames, measurements, metadata, source)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify(folder, pcm=False):
    folder = Path(folder)
    report = json.loads((folder/'Mix.json').read_text(encoding='utf-8-sig'))
    cue = json.loads((folder/'Cues.json').read_text(encoding='utf-8-sig'))
    cut = frames(cue['black'])
    total = frames(cue['duration'])
    require(report['sample_rate'] == RATE and report['frames'] == total, 'Cue and mix duration differ.')
    for name in metadata():
        source(name)  # Hash, original sample rate and selected frame range.
    print(f'{len(metadata())} source cuts verified.')

    def load(name):
        rate, data = wavfile.read(folder/(name+'.wav'))
        require(rate == RATE and data.dtype == FLOAT and data.shape == (total,2),
                f'Wrong rate, format or length for {name}.')
        require(np.all(np.isfinite(data)), f'Non-finite samples in {name}.')
        require(not np.any(data[[0,-1]]), f'Open end in {name}.')
        return data

    master = load('Effects')
    check = np.zeros_like(master)
    for name in STEMS:
        data = load(name)
        if name != 'Tail':
            require(not np.any(data[cut:]), f'{name} continues after black.')
        check += data
    require(np.array_equal(check, master), 'The seven stems do not null against Effects.wav.')
    print(f'{total} stereo frames at {RATE} Hz. The seven stems sum exactly.')
    print(f'Only Tail may continue at and beyond sample {cut}.')
    stats = measurements(master, full=True)
    require(stats.get('true_peak_dbtp', -140.) <= cue['ceiling_dbtp'] + .003,
            'True peak exceeds the cue ceiling.')
    for key, value in stats.items():
        require(value == report['metrics']['Effects'][key], f'Mix meter mismatch for {key}.')
    print('Effects', stats)

    by_tag = {entry['event']:entry for entry in report['events']}
    require(len(by_tag)==len(report['events']), 'Duplicate event tag in the edit.')
    count = 0
    for j, step in enumerate(cue['steps']):
        name = f'contact.{j+1:02d}'
        event = by_tag.get(name)
        change = cue['events'].get(name)
        if change is False or isinstance(change,dict) and not change.get('enabled', True):
            require(event is None, f'Muted contact remains in edit: {name}.')
            continue
        if event is None and change is not None:
            continue  # A manual clip override can move it beyond the print.
        require(event is not None, f'Missing contact at {name}.')
        if change is None:
            require(event['landing_sample'] == frames(step['time']), f'Heel strike offset at {name}.')
        require(event['foot'] == step['foot'].upper()[0], f'Wrong foot at {name}.')
        count += 1
    print(f'{count} active contacts, {len(by_tag)} events.')
    if pcm:
        rate, data = wavfile.read(folder/'Effects24.wav')
        require(rate == RATE and data.shape == master.shape and data.dtype == np.int32
                and not np.any(data & 255), 'Expected stereo 24-bit PCM at 48000 Hz.')
        delta = float(np.abs(data.astype(float)/2.**31 - master).max())
        require(delta <= 1.51/2.**23, 'The PCM copy differs by more than 1.51 LSB.')
        print(f'PCM24 maximum dither and rounding difference: {delta:.3g}.')
    return stats


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path, nargs='?', default=ROOT/'work'/'sound')
    parser.add_argument('--pcm24', action='store_true', help='Check the optional Effects24.wav too.')
    args = parser.parse_args()
    verify(args.folder,args.pcm24)
