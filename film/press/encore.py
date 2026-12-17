"""12.5 s of sound for the paired shots after the complete 50 s film.

Build from the stereo stems, never from a compressed print of the film.
Keep the close perspective on Erik, with a single wooden chess piece at the end.
"""
from pathlib import Path
import argparse
import numpy as np
import soundfile as sf
from scipy import signal
import pyloudnorm as pyln

if __package__:
    from .takes import CUT, N
else:
    from takes import CUT, N

SR = 48000
FRAME = SR // 30
LENGTH = N * FRAME
TIME = np.arange(LENGTH) / SR


def amp(db):
    return 10. ** (db / 20.)


def fade(x, attack, release):
    y = x.copy()
    for duration, v in ((attack, y), (release, y[::-1])):
        n = min(len(y), round(SR * duration))
        if n:
            v[:n] *= (np.sin(np.linspace(0., np.pi / 2., n)) ** 2)[:, None]
    return y


def band(x, lo, hi):
    return signal.sosfilt(signal.butter(2, [lo, hi], fs=SR, btype="band",
                                       output="sos"), x, axis=0)


def ride(points):
    t, db = np.array(points).T
    return amp(np.interp(TIME, t, db))[:, None]


def lay(y, x, start):
    """Mix, with the offset in samples. Negative starts are allowed."""
    a, b = max(0, start), min(len(y), start + len(x))
    if b > a:
        y[a:b] += x[a - start:b - start]


def actor(stem):
    # Keep 190 ms past 'box' so the final consonant survives the cut.
    out = np.zeros((LENGTH, 2))
    at = 0
    pre, post = round(.104 * SR), round(.190 * SR)
    for _, first, last, _ in CUT:
        lo, hi = (first - 1) * FRAME, last * FRAME
        clip = stem[lo - pre:hi + post]
        lay(out, fade(clip, .102, .144), at - pre)
        at += hi - lo
    return out


def wood():
    """Felt, edge contact, base settling, then the short response of the board."""
    # Retain the particular edge contacts of the chosen take from the foley pass.
    rng = np.random.Generator(np.random.PCG64(17803).advance(95983))
    pitch, pan = .954, -.073
    t = np.arange(round(SR * .65)) / SR
    noise = rng.standard_normal(len(t))
    scrape = band(noise, 740, 6200) * np.sin(np.pi * np.minimum(t / .115, 1)) ** 2
    click = .037 * scrape
    edge = band(noise, 750, 12400)
    for dt, weight in ((.108, 1.), (.126, .48), (.153, .082)):
        u = np.maximum(t - dt, 0.)
        click += .68 * weight * edge * (u > 0) * np.exp(-490 * u)
        for f, decay, level in ((119, 52, .28), (184, 67, .31), (286, 82, .4),
                                (396, 76, .31), (534, 113, .22), (811, 122, .184),
                                (1015, 164, .24), (1421, 206, .235), (1873, 243, .174),
                                (2499, 274, .17), (3315, 310, .24), (5401, 334, .14)):
            scale = (1.0 if f < 700 else pitch) * rng.uniform(.993, 1.007)
            phase = rng.uniform(-np.pi, np.pi)
            click += weight * level * (np.sin(2 * np.pi * f * scale * u + phase) *
                                         np.exp(-decay * u) * (1 - np.exp(-11000 * u)))
    click /= np.max(np.abs(click))
    out = click[:, None] * np.sqrt([1 - pan, 1 + pan])
    for lag, gain, side in ((.0098, .15, 1), (.0156, -.126, 0), (.026, .086, 1),
                            (.0393, .069, 0), (.048, -.048, 1)):
        k = round(SR * lag)
        out[k:, side] += gain * click[:-k]
    return out


def build(sound, output):
    """Write the coda alone to a 24-bit stereo WAV. No leading padding."""
    def stem(key):
        x, rate = sf.read(Path(sound) / (key + ".wav"))
        if rate != SR or x.shape != (50 * SR, 2):
            raise ValueError("Expected a 50 second 48 kHz stereo stem for " + key)
        return x

    def section(key, start):
        i = round(start * SR)
        return stem(key)[i:i + LENGTH]

    y = np.zeros((LENGTH, 2))
    # Cloth, footsteps and breath follow the same cuts as the voice.
    y += actor(stem("Breath")) * amp(1.7)
    y += band(actor(stem("Cloak")), 138, 8460) * amp(3.1)
    boots = band(actor(stem("Boots")), 92, 4900)
    y += boots * amp(-9.8)
    dry = actor(stem("Erik")) * amp(-1.25)
    y += dry
    walls = band(dry.mean(axis=1), 190, 3200)
    for delay, gain, side in ((.0076, .032, 0), (.0127, -.038, 1),
                              (.0191, -.028, 0), (.0276, .017, 1)):
        k = round(SR * delay)
        y[k:, side] += walls[:-k] * gain
    y += band(section("Street", .5), 132, 1080) * amp(-14.6)
    y += band(section("Runoff", 3), 1220, 5800) * amp(-14.5)
    y += band(section("Steel", 20.6), 262, 1170) * ride(
        [(0, -49), (4.74, -34), (5.9, -21), (7.43, -20.4),
         (8.83, -22), (9.67, -31), (12.5, -44)])
    # 11.855 s, over 200 ms after the last trace of the final consonant.
    lay(y, wood() * amp(-15.55), round(11.747 * SR))
    y = fade(y, .136, .45)
    tp = np.max(np.abs(signal.resample_poly(y, 4, 1, window=("kaiser", 9.6), axis=0)))
    loud = pyln.Meter(SR).integrated_loudness(y)
    gain = min(-2.15 - 20 * np.log10(tp), -20.2 - loud)
    y *= amp(gain)
    output = Path(output)
    output.parent.mkdir(exist_ok=True, parents=True)
    sf.write(output, y, SR, subtype="PCM_24")
    print(output.name, len(y), "samples", round(loud + gain, 2), "LUFS",
          round(20 * np.log10(tp) + gain, 2), "dBTP")
    return output


if __name__ == "__main__":
    film = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sound", type=Path, default=film / "masters/Project/Sound")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    build(args.sound, args.output or film / "work" / "Press" / "Sound" / "room.wav")
