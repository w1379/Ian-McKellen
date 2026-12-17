"""Old Town · location sound and close foley. Run as a script, offline.

    python -B film/src/foley.py --cue film/source_audio/Cue.json --out film/work/sound --pcm24

The resolved Cues.json can be edited and rerendered.
The seven floating-point stereo stems sum at unity to Effects.wav.
"""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path

import numpy as np

from foley_dsp import (ROOT, FLOAT, STEMS, Session, gain, frames,
                       anchored_rng, motion, smooth, fade, band, color,
                       unit, take, noise)
from foley_steel import draw_sky


def walking(cue):
    """Small asymmetries precede a deliberate transfer of weight to the last foot."""
    start, stop, pace = cue['first_step'], cue['stop'], cue['step_period']
    span = stop-start
    if span <= 0. or pace <= 0.:
        raise ValueError('A positive walking interval and pace are required.')
    rng = anchored_rng(cue['seed'], 'pace')
    count = max(1, round((span - min(.89, span*.095))/pace))
    phase = np.arange(count, dtype=float)
    gaps = pace + rng.normal(0., .017, count) + .018*np.sin(phase*.86)
    gaps += .014*np.cos(phase*np.pi)
    gaps += .298*smooth((phase - count + 5.)/4.)
    gaps[-1] += .105
    times = start + np.r_[0., np.cumsum(gaps)]*span/gaps.sum()
    return [round(float(t), 6) for t in times]


def resolve(data):
    cue = dict(duration=50., first_step=.234, stop=22.66, step_period=.632,
               anomaly=12.87, sky_start=28., sky_full=36.3, black=47.7,
               seed=1691, dialogue=[], events={}, faders_db={}, master_db=0.,
               reflections_db=0., ceiling_dbtp=-6., perspective=[])
    unknown = set(data) - set(cue) - {'steps'}
    if unknown:
        raise ValueError(f'Unknown cue keys: {sorted(unknown)}')
    cue.update(data)
    if set(cue['faders_db']) - set(STEMS):
        raise ValueError('Unknown stem name in faders_db.')
    if cue['ceiling_dbtp'] > 0.:
        raise ValueError('ceiling_dbtp must be at or below 0.')
    previous = -1.
    for t, distance, pan in cue['perspective']:
        if not previous < t <= cue['duration'] or not 0. < distance or not -1. <= pan <= 1.:
            raise ValueError('Expected increasing [seconds, positive distance, pan in -1..1] keys.')
        previous = t
    values = cue['steps'] if 'steps' in cue else walking(cue)
    steps = []
    for j, item in enumerate(values):
        s = dict(item) if isinstance(item, dict) else {'time': float(item)}
        extra = set(s) - {'time','foot','pan','distance','weight','wet','scuff'}
        if 'time' not in s or extra:
            raise ValueError(f'Check options for contact {j+1}: {s}')
        s.setdefault('foot', ('L', 'R')[j%2])
        if s['foot'].upper() not in ('L', 'R', 'LEFT', 'RIGHT'):
            raise ValueError(f'Unknown foot at contact {j+1}.')
        if not 0. <= s['time'] < cue['duration'] or (j > 0 and s['time'] <= steps[-1]['time']):
            raise ValueError('Step times must increase and fall inside the edit.')
        steps.append(s)
    cue['steps'] = steps
    if 'stop' not in data and 'steps' in data and steps:
        cue['stop'] = steps[-1]['time']
    return cue


def city(s):
    """South across the bridge. Leave the station to one side below the listener."""
    at = s.at
    # A distant, already moving town. No looped sirens, cabin voices or music.
    road = take('Road', 7.6, 31.25, .923)
    road = color(band(road, 48., 6400.), 62., 176., -3.7)
    s.put('Street', 'street.bed', -.43, road, -35.1, pan=-.03, width=.91,
          edges=(.52, 3.), measure='rms', origin='Road')
    # Light wind variation carried by both parapets, independent above 300 Hz.
    for i, (lo, hi, level, pan) in enumerate([(63.,303.,-39.5,-.14), (147.,962.,-45.4,.52),
                                              (550.,2370.,-51.8,-.62)]):
        rng = s.rng('air.'+str(i))
        x = noise(rng, s.n, lo, hi)
        x *= gain(motion(rng, s.cue['duration'], 1.53-i*.3, 3.4))
        s.put('Street', f'street.wind.{i}', 0., x, level, pan=pan, measure='rms')
    # A car crosses the far end of the bridge. Light on the tyres before
    # the solid engine pass. A second wash follows at a different bearing.
    s.clip('Street', 'street.passing', at(3.26)-2.73, 'Pass', 4.23, 6.5, .947, -37.2,
           low=81., high=2590., pan=[(0., .61), (2., .37), (3.1, -.22), (6., -.62)],
           edges=(.91, 1.62), measure='rms')
    s.clip('Street', 'street.wet_nearside', at(8.67)-4.93, 'Tyres', 18.9, 11.99, .929, -39.6,
           low=63., high=4640., pan=[(0., -.68), (4., -.38), (5.4, .27), (10., .82)],
           width=.55, edges=(2.67, 2.), measure='rms')
    s.clip('Street', 'street.market', at(15.76)-3.7, 'Tyres', 2.85, 8.3, .81, -38.6,
           low=76., high=2260., pan=(.73, .41), width=.31,
           edges=(2., 2.87), measure='rms')
    s.clip('Street', 'street.rail', at(10.5)-1.35, 'Rail', 6.75, 5.76, .928, -41.2,
           low=218., high=3950., pan=(-.64, -.39), edges=(.94, 1.6), measure='rms')
    # Sparse calls, deliberately placed asymmetrically above the traffic.
    s.clip('Street', 'street.birds', at(.71), 'Birds', .26, 3.47, .979, -35.4,
           low=2090., high=7080., pan=.52, edges=(.52, .81))
    s.clip('Street', 'street.gull', at(5.31), 'Rookery', .27, 1.67, 1.075, -36.3,
           low=516., high=4660., pan=-.37, edges=(.29, .61))
    s.ride('Street', [(0., -.46), (4.8, .6), (9., -.6), (12.8, 0.), (13.36, -2.7),
                      (14.5, -1.6), (17., -7.1), (20.4, -15.4), (23.5, -25.),
                      (27., -39.), (30., -76.), (45., -86.)])

    # Water retained in the kerb and a drain at the lamp base. The distant
    # scatter dies before the isolated last tick on the iron rail.
    for side, start, offset, length, rate, db, pan in [
            ('west',-.32,.36,17.26,.705,-52.4,.63), ('east',1.12,12.8,13.73,.836,-55.3,-.74)]:
        bed = band(take('Water',offset,length,rate),478.,7120.)
        bed = np.tanh(.217*unit(bed))
        s.put('Runoff','drain.'+side,start,bed,db,pan=pan,measure='rms',
              edges=(.71,3.12),origin='Water')
    for i, (t, side, level) in enumerate([(1.09,.46,-31.1), (2.88,.55,-33.), (4.59,-.57,-34.),
                                         (7.23,.67,-34.), (11.68,-.31,-35.), (14.81,.38,-33.),
                                         (18.09,-.53,-37.2), (22.29,.3,-36.3)]):
        rng = s.rng('drips'+str(i))
        data = take('Water', rng.uniform(1.,26.), 1.9, speed=rng.uniform(.48,.64))
        pos = int(np.argmax(abs(data[frames(.045):-frames(.28)])))+frames(.045)
        x = band(data[pos-frames(.023):pos+frames(.124)], 353., 9430.)
        s.put('Runoff', 'drain.drop.'+str(i), at(t)-.023, x, level-2.2, pan=side,
              edges=(.022, .103), origin='Water')
    s.ride('Runoff', [(0., -1.4), (5., .36), (11., -.91), (14., .53), (18., -2.74),
                      (20.4, -8.3), (22.39, -9.), (24.1, -48.), (26., -80.)])


# Transient anchors in the original 48 kHz recordings. Different attacks
# serve different functions. The sole roll is independent of the heel.
HEEL_A = [.346, 1.118, 1.892, 2.678, 3.428, 5.944, 6.746, 7.536, 8.276,
          9.076, 9.822, 11.670, 12.832, 13.522, 14.278, 15.048, 15.826, 17.946, 18.946]
HEEL_B = [.684, 1.510, 2.284, 3.056, 3.770, 6.350, 7.124, 7.908, 8.678,
          9.478, 10.220, 11.980, 12.464, 13.158, 13.910, 15.504, 16.650, 18.404, 19.466]
GRIT = [.400,.724,1.098,1.422,1.788,2.126,2.482,2.828,3.186,3.536,3.900,
        4.246,4.628,4.968,5.328,5.682,6.030,6.386,6.774,7.128,7.506,7.864,8.228,8.572,8.966]
SCRAPE = [4.232,4.75,5.332,20.692,21.288,21.864,22.472,23.074,23.666,24.224,25.398]
THUMP = [.064,.894,1.75,2.52,3.338,4.204,5.09,5.984,6.938]
BRUSH = [.422,1.464,2.634,3.532,4.572,5.100,5.882,6.514,7.254]
HEM = [.462,1.349,1.57,1.826,2.081,2.837,3.04]


def deck(s, key, bank, n):
    """Reproducible shuffled bags. A take is not reused until its bag is empty."""
    rng = s.rng(key)
    ret = []
    while len(ret) < n:
        items = list(rng.permutation(bank))
        if ret and items[0] == ret[-1]:
            items = items[::-1]
        ret.extend(items)
    return ret


def point(cue, t, default):
    view = cue['perspective']
    if not view:
        return default
    return tuple(float(np.interp(t, [p[0] for p in view], [p[k] for p in view])) for k in (1, 2))


def feet(s):
    contacts = s.cue['steps']
    count = len(contacts)
    heels = {k: iter(deck(s, 'heels.'+k, a, count)) for k,a in [('L',HEEL_A),('R',HEEL_B)]}
    tread = deck(s, 'soles', GRIT, count)
    rubs = deck(s, 'scrapes', SCRAPE, count)
    weights = deck(s, 'thumps', THUMP, count)
    coat = deck(s, 'fabric', BRUSH, count)
    hem = deck(s, 'cloth', HEM, count)
    for i, step in enumerate(contacts):
        code = f'{i+1:02d}'
        name = 'contact.'+code
        rng = s.rng(name)
        t = float(step['time'])
        foot = step['foot'].upper()[0]
        side = 1. if foot=='L' else -1.
        progress = i/max(1,count-1)
        slowing = float(smooth((progress-.81)/.19))
        default = (1.58 + .82*math.cos(progress*3.3)**2, -.083 + .136*progress)
        distance, bearing = point(s.cue, t, default)
        d = float(step.get('distance', distance))
        if d <= 0.:
            raise ValueError('Camera distance must be positive.')
        pan = float(step.get('pan', bearing + side*.092/max(1., d)))
        body_db = float(np.clip(-11.6*math.log10(d/1.9), -12., 3.3))
        walk = 1. - .086*slowing + .047*side + float(rng.normal(0., .039))
        weight = max(.01, float(step.get('weight', walk)))
        wet = float(step.get('wet', rng.uniform(.23, .73)))
        stop = i == count-1
        load_db = 20.*math.log10(weight) + body_db
        edge = float(next(heels[foot]))
        rate = float(np.clip(.846 + .026*side + rng.normal(0., .035) - .054*slowing, .735, .96))
        height = float(np.clip(8750./(1.+.175*(d-1.)), 3440., 9730.))
        pad = .025
        buf = np.zeros(frames(.836), dtype=FLOAT)
        # The chosen heel transient is exactly on the contact frame.
        def layer(asset, anchor, speed, src_length, offset, db, hp, lp, tail=.07):
            start = anchor-pad*speed
            wav = take(asset, start, src_length, speed=speed, mono=True)
            wav = fade(band(wav, hp, lp), .014, tail)
            a = frames(offset)
            b = min(a+len(wav), len(buf))
            buf[a:b] += unit(wav, 'peak')[:b-a] * gain(db)
        layer('Stone', edge, rate, .262, 0., -.5, 72., height)
        layer('Canvas', weights[i], .626 + rng.uniform(-.056, .068), .249,
              rng.uniform(.001, .010), -5.7 + rng.uniform(-1.6, 1.24), 52., 237., .107)
        # Change both surface grain and heel-to-toe timing without shifting sync.
        toe = rng.uniform(.047, .094) + .04*slowing
        layer('Grit', tread[i], rate * rng.uniform(.859, 1.02), .243, toe,
              -8.1 + rng.uniform(-1.8, 1.86), 136., 3790.)
        wet_in, wet_rate = rng.uniform(2.,26.), rng.uniform(.44,.688)
        if wet > 0.:
            layer('Water', wet_in, wet_rate, .105, toe+.015,
                  -21.4 + 20.*math.log10(max(.04, wet)), 713., 7610., .14)
        scrape = step.get('scuff', stop or i in (3, 12, 20) or rng.random()<.13)
        if scrape:
            layer('Stone', rubs[i], .687 + rng.uniform(-.042, .079), .228, toe+.083,
                  (-9.7 if stop else -15.2) + rng.uniform(-1.,.83), 310., 5290., .128)
        peak = -15.8 + load_db + rng.uniform(-1.64, 1.26) - (1. if stop else 0.)
        s.put('Boots', name, t-pad, buf, peak, pan=pan, width=0., origin='Stone/Grit/Canvas/Water')
        if s.log and s.log[-1]['event']==name:
            s.log[-1].update(foot=foot, heel_anchor=edge, heel_speed=round(rate, 5),
                             landing_sample=s.log[-1]['start_sample']+frames(pad), sole_delay=round(toe, 5), scuff=bool(scrape))
        # A wool cape travels later than the stance leg. Its return catches
        # at the shoulder. Let individual folds settle across the next beat.
        r = s.rng('mantle.'+code)
        swing = -.145 + r.normal(0.,.053) + .063*slowing
        seam = pan - .139*side
        if r.random() < .84 or stop:
            s.clip('Cloak', 'mantle.wing.'+code, t+swing-.13, 'Sail', r.uniform(.3,25.),
                   r.uniform(.381,.66), r.uniform(.736,.962),
                   -31.1+body_db+r.uniform(-3.6,2.9), low=141., high=3190.,
                   pan=(seam, pan+.13*side), edges=(.114,.202))
        if r.random() < .62 or stop:
            # Dense fibres follow a fold's pressure with a softer release.
            # Keep their noise independent of the stance rhythm.
            thread = s.rng('nap.'+code)
            sample = take('Fold',coat[i]-.115,r.uniform(.246,.335),r.uniform(.31,.491))
            envelope_in = abs(band(sample,314.,2860.))
            shape = band(envelope_in,0.,thread.uniform(5.,12.),zero=True)
            grain = noise(thread,len(sample),thread.uniform(130.,285.),thread.uniform(910.,1470.))
            felt = grain * np.clip(unit(shape), 0., 2.)
            sharp = unit(band(sample,452.,thread.uniform(1310.,2940.)))
            raw = felt + sharp * thread.uniform(.29,.73)
            s.put('Cloak','mantle.fold.'+code,t+swing-.084,raw,
                  -36.4+body_db+r.uniform(-4.,3.5),pan=seam,edges=(.227,.31),origin='Fold + fibres')
        if r.random() < .36 or stop:
            s.clip('Cloak', 'mantle.edge.'+code, t+r.uniform(.137,.26), 'Hem', hem[i]-.05, .242,
                   r.uniform(.62,.84), (-30.3 if stop else -32.3)+body_db+r.uniform(-2.,1.8),
                   low=141., high=2880., pan=pan+.18*side, width=.49, edges=(.055,.133))


def fabric(s):
    # Gusts have their own timing. There is no automatic rustle on every footfall.
    for tag, ref, offset, length, speed, level, pan in [
        ('opening', .22, 11.19, 2.09, .89, -32.5, .23),
        ('edge', 6.17, 4.02, 1.88, .78, -31.1, -.21),
        ('warning', 14.92, 15.41, 1.71, .794, -33.2, .13),
        ('settle', 20.75, 21.14, 1.42, .81, -30.1, -.19),
        ('turn', 22.47, 17.31, 1.28, .83, -34.6, .14),
        ('lift', 28.91, .96, 3.66, .702, -29.3, -.25),
        ('strain', 32.7, 13.89, 2.48, .724, -28.6, .18),
        ('rest', 36.96, 23.4, 1.29, .837, -33.8, .11),
        ('last', 42.52, 5.81, 2.16, .692, -31.6, -.18)]:
        x = band(take('Sail', offset, length, speed), 105., 6890.)
        s.put('Cloak', 'gust.'+tag, s.at(ref), x, level,
              pan=(pan, -pan*.84), edges=(.337,.529), origin='Sail')
    for i, (ref, offset, rate, level, pan) in enumerate([
            (21.18,2.012,.671,-31.6,.17), (22.76,1.287,.691,-35.,-.19),
            (30.72,.286,.569,-29.6,-.3), (33.58,1.25,.655,-32.,.22),
            (34.26,2.10,.789,-30.9,.08), (38.04,.304,.666,-35.,.11),
            (42.94,1.477,.586,-33.1,-.24)]):
        s.clip('Cloak', f'gust.tip.{i}', s.at(ref), 'Hem', offset, .541, rate, level,
               low=169., high=3890., pan=pan, width=.63, edges=(.097,.29))


def render(data=None, out=None, pcm=False):
    cue = resolve(data or {})
    sound = Session(cue)
    print('Location and close foley', flush=True)
    city(sound)
    feet(sound)
    fabric(sound)
    print('Structure and atmosphere', flush=True)
    draw_sky(sound)
    print('Returns and stem print', flush=True)
    return sound.finish(out or ROOT/'work'/'sound', pcm=pcm)


def main():
    parser = argparse.ArgumentParser(description='Rebuild the seven stereo effects stems and unity premix.')
    parser.add_argument('--cue', type=Path, default=ROOT/'source_audio'/'Cue.json',
                        help='Cue JSON, in seconds. Default: film/source_audio/Cue.json.')
    parser.add_argument('--out', type=Path, default=ROOT/'work'/'sound')
    parser.add_argument('--pcm24', action='store_true', help='Also print Effects24.wav as 24-bit PCM.')
    args = parser.parse_args()
    data = json.loads(args.cue.read_text(encoding='utf-8-sig'))
    render(data, args.out, args.pcm24)


if __name__ == '__main__':
    main()
