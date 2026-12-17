"""48 kHz stereo sound editorial tools. All times in seconds, levels in dBFS."""
from __future__ import annotations
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
import hashlib
import json
import math
import wave

import numpy as np
from scipy import signal
from scipy.io import wavfile


RATE = 48000
ROOT = Path(__file__).resolve().parents[1]
LIB = ROOT / 'assets' / 'foley'
STEMS = ('Street', 'Runoff', 'Boots', 'Cloak', 'Pressure', 'Steel', 'Tail')
FLOAT = np.float32


def frames(seconds):
    return int(round(float(seconds) * RATE))


def seconds(n):
    return np.arange(n, dtype=FLOAT) / FLOAT(RATE)


def gain(db):
    return np.power(10., np.asarray(db, dtype=FLOAT) * .05)


def loglevel(amp):
    return round(20. * math.log10(max(float(amp), 1.e-7)), 3)


def rms(x):
    return float(np.sqrt(np.mean(np.square(x), dtype=np.float64))) if x.size else 0.


def smooth(x):
    x = np.clip(x, 0., 1.)
    return x*x*(3.-2.*x)


def envelope(t, points, smooth_curve=True):
    """Piecewise interpolation. Times outside the list hold the endpoint."""
    p = np.asarray(points, dtype=FLOAT)
    if len(p) == 1:
        return np.full_like(t, p[0, 1])
    order = np.argsort(p[:, 0], kind='stable')
    tx, values = p[order].T
    if not smooth_curve:
        return np.interp(t, tx, values).astype(FLOAT)
    out = np.empty(len(t), dtype=FLOAT)
    i = 0
    current = values[0]
    for j, (end, target) in enumerate(zip(tx, values)):
        k = int(np.searchsorted(t, end))
        if k > i:
            if j == 0 or current == target:
                out[i:k] = current
            else:
                x = (t[i:k] - tx[j-1]) / max(float(end - tx[j-1]), 1.e-8)
                out[i:k] = current + (target - current) * smooth(x)
        i, current = k, target
    out[i:] = current
    return out


def fade(x, start=.01, end=.07):
    """Taper both ends in place. Never overlap an attack and the next event."""
    for span, forward in ((start, True), (end, False)):
        n = min(len(x), max(0, frames(span)))
        if n:
            piece = x[:n] if forward else x[::-1][:n]
            a = smooth(np.linspace(0., 1., n, dtype=FLOAT))
            piece *= a if x.ndim == 1 else a[:, None]
    return x


def unit(x, by='rms'):
    divisor = rms(x) if by == 'rms' else np.max(np.abs(x))
    return x / max(divisor, 1.e-10)


def band(x, low=0., high=0., order=2, zero=False):
    """A moderate Butterworth slope per edge. Filter at float64 precision."""
    if not low and not high:
        return x.astype(FLOAT, copy=False)
    cut = (low, high) if low and high else (low or high)
    kind = 'bandpass' if low and high else ('highpass' if low else 'lowpass')
    sos = signal.butter(order, cut, btype=kind, output='sos', fs=RATE)
    operation = signal.sosfiltfilt if zero else signal.sosfilt
    return operation(sos, x, axis=0).astype(FLOAT)


def color(x, low, high, db, order=1):
    """Parallel EQ with a zero-phase send so polarity survives dialogue ducking."""
    return x + (gain(db) - 1.) * band(x, low, high, order=order, zero=True)


def noise(rng, n, lo, hi):
    return unit(band(rng.standard_normal(n, dtype=FLOAT), lo, hi))


def motion(rng, duration, step, amplitude):
    """A continuous stochastic ride, in the caller's units."""
    knots = np.arange(-step, duration + 2.*step, step)
    values = rng.uniform(-amplitude, amplitude, len(knots))
    return envelope(seconds(frames(duration)), list(zip(knots, values)))


def scale_time(x, speed, rate=RATE):
    if not np.isfinite(speed) or speed <= 0.:
        raise ValueError('Playback speed must be positive.')
    if speed == 1. and rate == RATE:
        return x.copy()
    r = Fraction(RATE / (rate * float(speed))).limit_denominator(560)
    return signal.resample_poly(x, r.numerator, r.denominator, axis=0).astype(FLOAT)


def stereo(x, pan=0., width=1.):
    """Constant-power pan for a point source. Stereo sources retain their side."""
    pan = np.asarray(pan, dtype=FLOAT).clip(-1., 1.)
    ang = (pan + 1.) * (np.pi*.25)
    mid = x if x.ndim == 1 else (x[:, 0] + x[:, 1])*.5
    left = mid*np.cos(ang)*1.41421356
    right = mid*np.sin(ang)*1.41421356
    if x.ndim == 2 and width:
        side = (x[:, 0] - x[:, 1]) * (.5 * width) * (1. - .64*np.abs(pan))
        left += side
        right -= side
    return np.column_stack((left, right)).astype(FLOAT)


@lru_cache(maxsize=1)
def metadata():
    return json.loads((LIB / 'Sources.json').read_text(encoding='utf8'))


@lru_cache(maxsize=24)
def source(name):
    entry = metadata()[name]
    path = LIB / entry['file']
    if hashlib.sha256(path.read_bytes()).hexdigest() != entry['sha256']:
        raise ValueError('Recording changed since edit: ' + name)
    rate, x = wavfile.read(path)
    if len(x) != entry['frames'][1] - entry['frames'][0] or rate != entry['source']['rate']:
        raise ValueError('Incorrect rate or length: ' + name)
    if x.dtype.kind == 'i':
        x = x.astype(FLOAT) * FLOAT(2. ** (1 - x.itemsize*8))
    return rate, x


def take(name, start=0., length=None, speed=1., reverse=False, mono=False):
    """Cut *source* seconds first. Pitch and duration change together."""
    rate, data = source(name)
    offset = int(round(start * rate))
    stop = len(data) if length is None else offset + int(round(length * rate))
    if (offset < 0 or stop < offset + 2 or stop > len(data) + 2):
        raise ValueError(f'Bad source range {name} [{start}, {length}] of {len(data)/rate:.4f} s')
    x = data[offset:stop]
    if mono and x.ndim == 2:
        x = x.mean(axis=1)
    return scale_time(x[::-1] if reverse else x, speed, rate=rate)


def anchored_rng(seed, tag):
    """Independent per-event streams let an edited track leave the others intact."""
    bits = hashlib.sha256(f'{seed}/{tag}'.encode('utf8')).digest()[:8]
    return np.random.default_rng(int.from_bytes(bits, 'little'))


def pcm24(path, x, seed=1978):
    """24-bit stereo reference. Dither non-silent samples only."""
    rng = np.random.default_rng(seed)
    dither = rng.random(x.shape) - rng.random(x.shape)
    q = np.rint(x * 8388608. + dither * (x != 0)).clip(-8388608, 8388607).astype('<i4')
    with wave.open(str(path), 'wb') as f:
        f.setnchannels(2)
        f.setsampwidth(3)
        f.setframerate(RATE)
        f.writeframes(q.view(np.uint8).reshape(-1, 4)[:, :3].tobytes())


def measurements(x, full=False):
    """Stereo checks. BS.1770 K weighting and two-stage block gating, 48 kHz."""
    peak = np.max(np.abs(x))
    if peak < 1e-10:
        return {'peak_dbfs': -140., 'rms_dbfs': -140., 'integrated_lufs': None}
    table = np.array([
        [1.53512485958697, -2.69169618940638, 1.19839281085285, 1., -1.69065929318241, .73248077421585],
        [1., -2., 1., 1., -1.99004745483398, .99007225036621]
    ])
    y = signal.sosfilt(table, x, axis=0)
    step = RATE // 10
    energy = np.sum(y*y, axis=1)
    if len(x) >= step*4:
        blocks = energy[:len(x)//step*step].reshape(-1, step).mean(axis=1)
        average = np.convolve(blocks, np.full(4, .25), mode='valid')
    else:
        average = np.array([energy.mean()])
    above = average[average > 10.**((-70.+.691)/10.)]
    integrated = None
    if len(above):
        kept = above[above > .1*above.mean()]
        integrated = round(-.691 + 10.*math.log10(float(kept.mean())), 2)
    l, r = x.T
    corr = np.mean(l*r, dtype=np.float64)/max(1.e-15, rms(l)*rms(r))
    out = dict(peak_dbfs=loglevel(peak), rms_dbfs=loglevel(rms(x)), integrated_lufs=integrated,
               lr_correlation=round(float(corr), 3))
    if full:
        tp = max(np.max(np.abs(signal.resample_poly(ch, 4, 1))) for ch in x.T)
        out.update(true_peak_dbtp=loglevel(tp),
                   bass_correlation=round(float(np.corrcoef(band(x, 18., 104.).T)[0, 1]), 3))
    return out

# Each cluster is (excess path in metres, bearing, relative gain).
# The nearest return is below the rail, then the parapet, then the opposing
# facade. Distant energy survives under a separate, high-damped late tail.
_SPACES = {
    'curb': (.68, .026, .36, [(2.1, -.21, .60), (4.7, .76, .49), (9.8, -.81, .46),
                             (19.6, .48, .39), (29.3, -.34, .31), (46.8, .72, .19)]),
    'station': (1.53, .056, .63, [(6.8, -.72, .46), (16.2, .52, .65), (30., -.49, .52),
                                 (41.5, .16, .49), (57.4, .85, .32), (73., -.66, .26)]),
    'sky': (3.35, .143, .91, [(21., .53, .56), (36.6, -.84, .58), (56., .68, .49),
                              (74., -.45, .41), (142., .15, .31), (191., -.72, .27),
                              (316., .69, .16)]),
    'beyond': (4.89, .193, 1.38, [(32., -.21, .63), (68., .81, .54), (92., -.72, .52),
                                  (177., .32, .52), (260., -.51, .35), (411., .65, .26)])
}


@lru_cache(maxsize=4)
def response(name):
    decay, scatter, amount, taps = _SPACES[name]
    rng = anchored_rng(16535, name)
    n = frames(decay + scatter)
    t = seconds(n)
    h = np.zeros((n, 2), dtype=FLOAT)
    for distance, pan, level in taps:
        for sub in range(6):
            lag = distance / 343. + rng.uniform(.002, .011) * (sub > 0)
            value = level if not sub else level * rng.uniform(-.31, .29)
            for c, direction in enumerate((-1., 1.)):
                j = frames(lag - .00029*pan*direction)
                h[j, c] += value * math.sqrt(1. + direction*pan)
    # Late reflections are independent above the low mids. Treble decays fastest.
    for low, high, life, weight in ((87, 422, 1., .53), (340, 1650, .78, .72),
                                     (1430, 5560, .46, .53)):
        rise = smooth((t - scatter) / (.06*decay))
        mask = rise * np.exp(-6.91 * np.maximum(t-scatter, 0.) / (life*decay))
        centre = noise(rng, n, low, high)
        for c in range(2):
            diffuse = noise(rng, n, low, high) + centre * (.91 if high < 500 else .26)
            diffuse *= mask
            h[:, c] += diffuse * (amount*weight / np.linalg.norm(diffuse))
    return band(h, 82, 6180)


def reflections(x, name, wet_db):
    """Return the early/late send in the source stem, aligned to picture."""
    on = np.flatnonzero(np.max(np.abs(x), axis=1) > 1.e-8)
    if not len(on):
        return
    ir = response(name)
    a, b = int(on[0]), int(on[-1])+1
    direct = x[a:b].mean(axis=1)
    wet = np.column_stack([signal.oaconvolve(direct, ir[:, c])[:len(x)-a] for c in (0, 1)])
    norm = math.sqrt(np.sum(direct*direct, dtype=np.float64) / max(1.e-16,
                           np.sum(wet*wet, dtype=np.float64) * .5))
    x[a:a+len(wet)] += wet * gain(wet_db)*norm


class Session:
    """Sample-aligned stereo stems with a common picture clock."""

    def __init__(self, cue):
        self.cue = cue
        self.log = []
        self.offered = set()
        self.ref = np.array([0., 13., 21., 27., 35., 45., 48.])
        self.times = np.array([0.] + [cue[k] for k in (
            'anomaly', 'stop', 'sky_start', 'sky_full', 'black', 'duration')], dtype=float)
        if not np.all(np.isfinite(self.times)) or not np.all(np.diff(self.times) > 0.):
            raise ValueError('Expected 0 < anomaly < stop < sky_start < sky_full < black < duration.')
        self.n = frames(cue['duration'])
        self.t = seconds(self.n)
        self.stems = {name: np.zeros((self.n, 2), dtype=FLOAT) for name in STEMS}

    def rng(self, tag):
        return anchored_rng(self.cue['seed'], tag)

    def at(self, t):
        """Map reference edit times to picture landmarks. Audio runs at native speed."""
        if t < 0.:
            return t
        if t > self.ref[-1]:
            return float(self.times[-1] + t - self.ref[-1])
        return float(np.interp(t, self.ref, self.times))

    def ride(self, name, points):
        db = envelope(self.t, [(self.at(t), value) for t, value in points])
        self.stems[name] *= gain(db)[:, None]

    def put(self, name, tag, start, x, level, *, pan=0., measure='peak', width=.8,
            edges=(.003, .04), ride=None, origin='synthesis'):
        """One edit. Event overrides act on the clip start after picture retiming."""
        self.offered.add(tag)
        edit = self.cue['events'].get(tag, {})
        if edit is True:
            edit = {}
        elif edit is False:
            return
        elif isinstance(edit, (float, int)):
            edit = {'time': edit}
        elif not isinstance(edit, dict):
            raise ValueError(f'Expected a time, boolean or edit for event {tag}.')
        elif set(edit) - {'enabled','time','offset','pan','db'}:
            raise ValueError(f'Unknown option for event {tag}: {edit}')
        if not edit.get('enabled', True):
            return
        start = float(edit.get('time', start)) + float(edit.get('offset', 0.))
        pan = edit.get('pan', pan)
        level += float(edit.get('db', 0.))
        k = frames(start)
        stop = min(k + len(x), self.n)
        if k >= self.n or stop <= 0:
            return
        a = max(0, -k)
        if not np.all(np.isfinite(x)) or len(x) < 2:
            raise ValueError('Invalid samples for ' + tag)
        if np.ndim(pan):
            p = pan if np.ndim(pan) > 1 else [(0., pan[0]), (len(x)/RATE, pan[1])]
            pan = envelope(seconds(len(x)), p)
        z = stereo(x, pan, width)
        fade(z, *edges)
        if ride:
            z *= gain(envelope(seconds(len(z)), ride))[:, None]
        z = unit(z, measure) * gain(level)
        self.stems[name][max(0, k):stop] += z[a:stop-k]
        self.log.append(dict(stem=name, event=tag, start_sample=k, frames=len(x),
                             start=round(k/RATE, 6), level_db=round(level, 3),
                             reference=measure, origin=origin))

    def clip(self, name, tag, start, src, offset, length, rate, level, *,
             low=0., high=0., reverse=False, mono=False, **mix):
        x = take(src, offset, length, rate, reverse=reverse, mono=mono)
        x = band(x, low, high)
        self.put(name, tag, start, x, level, origin=src, **mix)
        if self.log and self.log[-1]['event'] == tag:
            self.log[-1].update(source_in=round(offset, 6), source_length=length,
                                speed=float(rate), reverse=bool(reverse))

    def dialogue_mask(self):
        result = np.zeros(self.n, dtype=FLOAT)
        for region in self.cue['dialogue']:
            if isinstance(region, dict):
                a, b = float(region['start']), float(region['end'])
            else:
                a, b = map(float, region[:2])
            if not 0. <= a < b <= self.n/RATE + .002:
                raise ValueError(f'Dialogue region outside edit [{a}, {b}]')
            e = envelope(self.t, [(a-.37, 0.), (a-.048, 1.), (b+.11, 1.), (b+.76, 0.)])
            np.maximum(e, result, out=result)
        return result

    def finish(self, folder, pcm=False):
        unknown = set(self.cue['events']) - self.offered
        if unknown:
            raise ValueError(f'Unknown event names in this edit: {sorted(unknown)}')
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        mask = self.dialogue_mask()
        # Duck broad energy gently. Make the larger cut in the presence band.
        sends = {'Street': ('station', -16.5), 'Runoff': ('curb', -14.5), 'Boots': ('curb', -10.7),
                 'Cloak': ('curb', -17.), 'Pressure': ('sky', -11.2), 'Steel': ('sky', -5.7),
                 'Tail': ('beyond', -5.3)}
        duck = {'Street': (1.4, 2.9), 'Runoff': (1.6, 2.1), 'Boots': (2., 2.8),
                'Cloak': (1.2, 2.2), 'Pressure': (2.3, 4.), 'Steel': (3., 4.8),
                'Tail': (3.5, 4.2)}
        master = np.zeros((self.n, 2), dtype=FLOAT)
        for name, buf in self.stems.items():
            if not np.any(buf):
                continue
            room, wet = sends[name]
            reflections(buf, room, wet + self.cue['reflections_db'])
            buf[:] = band(buf, 20., 19000., order=2)
            # Shared low end for mono fold-down and a stable phantom centre.
            side = band((buf[:, 0] - buf[:, 1])*.5, 0., 107., zero=True)
            buf[:, 0] -= side
            buf[:, 1] += side
            if self.cue['dialogue']:
                broad, notch = duck[name]
                presence = band(buf, 285., 4300., order=1, zero=True)
                buf += presence * (gain(-notch*mask) - 1.)[:, None]
                buf *= gain(-broad*mask)[:, None]
            end = self.n if name == 'Tail' else frames(self.cue['black'])
            buf[end:] = 0.
            fade(buf[:end], .021, .012 if name != 'Tail' else min(.67, .45*(self.n/RATE-self.cue['black'])))
            buf *= gain(self.cue['faders_db'].get(name, 0.) + self.cue['master_db'])
            master += buf
        before = measurements(master, full=True)
        safety = min(0., self.cue['ceiling_dbtp'] - before.get('true_peak_dbtp', -140.))
        master[:] = 0.
        stats = {}
        for name, buf in self.stems.items():
            buf *= gain(safety)
            master += buf
            stats[name] = measurements(buf)
            wavfile.write(folder/(name+'.wav'), RATE, buf)
        if not np.isfinite(master).all():
            raise ValueError('Non-finite master.')
        wavfile.write(folder/'Effects.wav', RATE, master)
        if pcm:
            pcm24(folder/'Effects24.wav', master)
        stats['Effects'] = measurements(master, full=True)
        order = sorted(self.log, key=lambda q: q['start_sample'])
        report = dict(sample_rate=RATE, frames=self.n, safety_gain_db=round(safety, 4),
                      metrics=stats, events=order)
        for filename, data in [('Mix.json', report), ('Cues.json', self.cue)]:
            (folder/filename).write_text(json.dumps(data, indent=2, ensure_ascii=False,
                                                    allow_nan=False)+'\n', encoding='utf8')
        print('Rendered', self.n, 'stereo samples per stem in', folder, flush=True)
        print(json.dumps(stats, indent=2), flush=True)
        return report
