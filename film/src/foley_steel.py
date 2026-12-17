"""Mechanical stress, air displacement and metal decay for The Iron Ring.

Raw contacts and short sections of bending metal supply the excitation. A
family of non-harmonic, damped modes links the close railing to the wide shot.
No sustained oscillator, music bed, voices or breathing are mixed here.
"""
from __future__ import annotations

import math
import numpy as np
from scipy import signal

from foley_dsp import (FLOAT, gain, frames, seconds, unit, fade, band,
                       envelope, motion, smooth, noise, take, color, stereo)


def pieces(rng, duration, choices, density, span, speed, lo, hi):
    """Asynchronous grains of real steel. No periodic trigger or repeated loop."""
    n = frames(duration)
    out = np.zeros((n, 2), dtype=FLOAT)
    time = -span[0]*.39
    while time < duration:
        name, offset, length = choices[int(rng.integers(0, len(choices)))]
        rate = float(np.exp(rng.uniform(*np.log(speed))))
        size = min(float(rng.uniform(*span))*rate, length*.94)
        start = offset + rng.uniform(0., length-size)
        x = take(name, start, size, rate, reverse=rng.random() < .28, mono=True)
        x = band(x, lo, hi)
        win = np.hanning(len(x)).astype(FLOAT)
        x = unit(x, 'peak')*win*gain(rng.uniform(-8., .8))
        a = frames(time)
        b = min(a+len(x), n)
        if b > max(0, a):
            out[max(0, a):b] += stereo(x[max(0, -a):b-a], rng.uniform(-.81, .81))
        time += float(rng.uniform(.27, 1.85)/density)
    return out


def modes(rng, scale, decay, n):
    """Impulse response of a loaded, flexing metal structure.

    Clustered modes split slightly with load. High frequencies die first.
    A shared slow pitch relaxation avoids static ringing across long tails.
    """
    t = seconds(n)
    out = np.zeros((n, 2), dtype=FLOAT)
    # The upper cluster follows the partial spacings of the plate recording.
    freq = (42.79, 59.42, 77.06, 98.71, 126.48, 151.37, 188.23, 245.73,
            306.21, 358.71, 418.97, 512.3, 642.2, 678.2, 749.4, 766.9,
            861.4, 880.9, 1039.8, 1343.74, 1731.45, 2448.78, 2716.1, 3329.)
    for f0 in freq:
        f = f0*scale*float(rng.uniform(.988, 1.012))
        if f > 10450 or f < 29.:
            continue
        life = float(decay * rng.uniform(.83, 1.25) / (1. + (f/653.)**.91))
        k = min(n, frames(life*1.42))
        t0 = t[:k]
        damper = np.exp(t0*(-6.908/life)) * (1.-np.exp(-t0*rng.uniform(128., 448.)))
        bend = rng.uniform(-.00112, .00267)*(1.-np.exp(-t0*5.4))
        amp = rng.uniform(.48, 1.) * (93./max(f,73.))**.34
        side = rng.uniform(-.81, .81) * float(smooth((f-81.)/276.))
        for offset, strength in [(0.,1.), (rng.uniform(-.012, .011), .31)]:
            v = np.sin((t0+bend)*(2.*np.pi*f*(1.+offset)) + rng.uniform(-np.pi,np.pi))
            out[:k] += stereo(v * damper * (amp*strength), side)
    return unit(out, by='peak')


def resonance(rng, strike, scale, time):
    """Drive metal deformation modes with measured micro-impacts."""
    if strike.ndim==2:
        strike = strike.mean(axis=1)
    ir = modes(rng, scale, time, frames(time))
    x = np.column_stack([signal.fftconvolve(strike, ir[:, i]) for i in range(2)])
    return unit(band(x, 33., 7400.), 'peak')


def swell(s, tag, start, duration, peak, span, pan, deep=.69):
    """Transient-free displacement of the surrounding air. Low band is shared."""
    rng = s.rng(tag)
    n = frames(duration)
    t = seconds(n)
    flow = noise(rng, n, 27., 112.)
    flow *= gain(motion(rng, duration, .318, 2.4))
    core = band(np.tanh(flow*.97), 33., 217.)
    texture = noise(rng, n, 112., 550.) * gain(motion(rng, duration, .179, 2.8))
    bright = noise(rng, n, 467., 2170.) * gain(motion(rng, duration, .113, 2.2))
    shape = envelope(t/duration, [(0., 0.), (.12, .127), (span,1.), (1.,0.)])
    body = (.87*flow + .59*core)*deep
    edge = (.34*texture + .092*bright) * shape
    x = stereo(body, 0.) + stereo(edge, envelope(t, [(0., pan), (duration,-pan)]))
    x *= shape[:,None]
    s.put('Pressure', tag, start, x, peak, width=1., edges=(.067,.16))


def pressure(s):
    """The disappearing street leaves a pressure trace behind the last footfall."""
    at = s.at
    start = at(10.86)
    # Two different portions of a contact recording. Fade between structures
    # as the listening position leaves the bridge. No recurring engine loop.
    layer = take('Earth', 1.73, 18.7, .91)
    layer = color(band(layer, 32., 514.), 405., 637., -7.)
    s.put('Pressure', 'pressure.rail', start, layer, -34.6, measure='rms',
          edges=(2.56,4.7), origin='Earth')
    moving = take('Earth', 17.24, 15.43, .715, reverse=True)
    moving = band(moving, 27., 293.)
    moving = color(moving, 65., 103., -3.6)
    low = np.tanh(unit(moving)*.741)
    s.put('Pressure', 'pressure.sky', at(23.47), .67*low+unit(moving), -29.8,
          measure='rms', edges=(4.45,3.6), origin='Earth')
    # Separate filtered air on the sides so the view opens before the low peak.
    left = band(take('Sail', 1.22, 14.2, .586), 125., 2180.)
    right = band(take('Sail', 11.93, 14.2, .586, reverse=True), 158., 2310.)
    wash = np.tanh(np.column_stack((unit(left),unit(right)))*.39)
    s.put('Pressure', 'pressure.air', at(21.75), wash, -45.8, width=.82,
          measure='rms', edges=(4.87, 3.11), origin='Sail')
    for i, (a,b,level,shape,pan,d) in enumerate([
            (11.83,15.44,-25.2,.384,-.46,.49), (17.89,22.36,-26.8,.46,.48,.82),
            (24.48,29.77,-22.6,.649,-.72,.74), (27.18,35.26,-18.9,.709,.91,1.),
            (31.84,38.72,-19.8,.397,-.72,.82), (37.64,42.92,-24.3,.33,.41,.75),
            (40.31,45.,-21.3,.854,.34,.64)]):
        swell(s, f'pressure.gust.{i}', at(a), at(b)-at(a), level, shape, pan, d)
    # Irregular ground movement. Compression below 80 Hz creates a subtle
    # audible overtone on small monitors without a discrete bass note.
    for i,(ref,source,length,speed,level,rev,pan) in enumerate([
            (12.61,.67,2.71,.687,-23.6,False,-.15),
            (18.39,1.21,2.66,.502,-25.6,True,.28),
            (26.68,.82,3.34,.509,-19.86,True,-.17),
            (31.72,1.11,3.37,.39,-14.5,False,.13),
            (37.73,1.41,2.48,.727,-28.2,True,-.18)]):
        x = band(take('Roll',source,length,speed,reverse=rev), 25., 389.)
        sat = np.tanh(2.18*unit(x, 'peak'))
        body = unit(x,'peak')+.39*band(sat, 83., 256.)
        s.put('Pressure',f'pressure.rock.{i}',at(ref),body,level,pan=pan,
              edges=(.357,.829),origin='Roll')
    s.ride('Pressure', [(0.,-60.),(10.8,-28.),(12.34,-8.4),(13.2,-.1),(14.2,.6),
                        (16.15,-3.4),(19.98,.3),(21.36,-1.8),(23.54,-11.9),
                        (25.6,-7.5),(27.52,.3),(29.53,-.7),(32.81,1.3),
                        (33.82,.73),(34.65,-.7),(35.09,-7.4),(36.78,-6.3),(39.23,-7.7),
                        (40.67,-9.2),(43.96,-10.3),(44.52,.2),(44.91,-4.3),(45.,-62.)])


def railing(s):
    """A small, physical fault in the foreground starts the change of scale."""
    at = s.at
    # A caught pin, the follow-through of its seat and a reply across the road.
    s.clip('Steel','rail.pin',at(13.)-.006,'Edge',.0,.175,.627,-25.1,
           low=608.,high=8420.,pan=.34,edges=(.008,.137))
    s.clip('Steel','rail.plate',at(13.021)-.068,'Plate',.013,.37,.461,-25.1,
           low=181.,high=6210.,pan=.29,edges=(.024,.26))
    s.clip('Steel','rail.joint',at(13.07),'Joint',1.914,.323,.567,-32.8,
           low=243.,high=3470.,pan=.23,edges=(.057,.193))
    s.clip('Steel','rail.echo',at(13.306),'Shackle',1.92,.78,.389,-31.6,
           low=281.,high=2630.,pan=-.42,edges=(.046,.677))
    s.clip('Steel','rail.latch',at(12.92),'Foundry',4.687,.386,.621,-23.5,
           low=121.,high=3120.,pan=.31,edges=(.043,.239))
    little = fade(band(take('Joint',1.81,.33,.72),108.,5310.), .036,.24)
    x = resonance(s.rng('steel.rail'),little,2.21,1.83)
    s.put('Steel','rail.return',at(12.974),x,-27.1,pan=(.28,-.13),width=.78,
          edges=(.012,.36),origin='Joint + modes')
    # Reverberation is more apparent than the cause in these distant ribbons.
    bend = pieces(s.rng('rail.draw'),3.71,
                  [('Bearing',.53,1.67),('Gate',.032,.69),('Joint',2.13,1.27)],
                  7.4,(.41,1.16),(.199,.42),74.,810.)
    s.put('Steel','rail.draw',at(14.36),bend,-31.,pan=(-.58,.14),
          edges=(.853,1.19),origin='Bearing/Gate/Joint')
    s.clip('Steel','rail.cold',at(17.46),'Shackle',.73,.681,.363,-35.1,
           low=244.,high=1730.,pan=.49,edges=(.434,1.24))
    s.clip('Steel','rail.load',at(19.78),'Plate',.127,.389,.154,-27.8,
           low=68.,high=1330.,pan=-.18,edges=(.73,1.4),reverse=True)
    s.clip('Steel','rail.unload',at(21.12),'Joint',2.69,.313,.541,-34.6,
           low=132.,high=4170.,pan=.21,edges=(.064,.583))
    # A low release from the railing remains after the town has died away.
    s.clip('Steel','rail.reveal',at(22.958)-.241,'Slab',.027,.356,.158,-31.2,
           low=88.,high=1180.,pan=-.21,edges=(.195,1.46))


def spread(rng, x, blur, pan, width=1.):
    """Remote structure, seen edge-on. Integrate radiation across an arc.

    Scatter the stress pulse across three overlapping arrival fans, with
    the bearings trading sides. Attenuate the late, longer paths at source.
    A common low register keeps the two sides coherent.
    """
    if x.ndim == 2:
        x = x.mean(axis=1)
    n = frames(blur*2.67)
    u = seconds(n) / blur
    h = np.zeros((n,2),dtype=FLOAT)
    for pos, mid, spread_width, weight, cutoff in (
        (-.87,.22,.29,.86,3430.),(.07,.58,.41,1.,2180.),(.79,1.03,.64,.73,1470.)):
        shape = (np.maximum(u,.001)**.46
                 * np.exp(-.5*((u-mid)/spread_width)**2)
                 * smooth((2.66-u)*1.51))
        shape = shape / np.linalg.norm(shape)
        start = 62.
        direction = pos*pan
        point = unit(band(rng.standard_normal(n,dtype=FLOAT),start,cutoff))
        sole = unit(band(rng.standard_normal(n,dtype=FLOAT),start,225.))
        for channel, side in enumerate((-1.,1.)):
            diffuse = noise(rng,n,180.,cutoff*.91)
            angle = math.sqrt(1. + direction*side)
            h[:,channel] += (point*angle + sole*.34 + diffuse*.87*width) * shape*weight
    out = np.column_stack([signal.fftconvolve(x, h[:, c]) for c in (0,1)])
    # Change scale, preserve the upper steel grain and reduce static ring.
    out = color(out, 216., 470., -2.7)
    return unit(out,'peak')


def wave(s,tag,start,source,offset,length,rate,level,lo,hi,pan,blur,edges):
    x = fade(band(take(source,offset,length,rate),lo,hi),*edges)
    z = spread(s.rng(tag),x,blur,pan)
    s.put('Steel',tag,start - .52*blur,z,level,width=.97,edges=(.27,.86),
          origin=source+' + arc')
    if s.log and s.log[-1]['event']==tag:
        s.log[-1].update(source_in=offset,source_length=length,speed=rate,
                          front_width=blur)



def overhead(s):
    """An asymmetric sequence of drawn metal, remote wavefronts, then buckling."""
    at = s.at
    drag = [('Gate',.03,.648), ('Joint',1.58,1.39), ('Bearing',.49,1.69),
            ('Mill',3.32,4.41), ('Plate',.069,.217), ('Foundry',3.11,5.64),
            ('Mill',1.1,5.8), ('Foundry',.426,4.37), ('Slab',.09,.31)]
    flake = [('Shackle',.073,3.137),('Foundry',.37,5.86),('Mill',3.33,3.62),
             ('Joint',1.717,2.01),('Teeth',.16,4.12),('Mill',2.4,4.49)]
    for tag,a,b,level,side,attack,release,rates in [
            ('under',23.98,29.62,-27.6,-.63,.52,.39,(.156,.36)),
            ('cross',26.78,34.58,-21.1,.64,.43,.26,(.102,.251)),
            ('fall',31.57,36.61,-19.1,-.48,.4,.46,(.081,.209)),
            ('debris',35.62,40.21,-30.7,.71,.27,.45,(.156,.34)),
            ('last',40.54,45.,-22.9,.51,.8,.097,(.123,.26))]:
        length = at(b)-at(a)
        rng = s.rng('sky.'+tag)
        x = pieces(rng,length,drag,12.7,(.41,1.52),rates,51.,1200.)
        # Air absorption removes the high frequencies from the heavy components.
        x = color(x, 271., 520., -2.6)
        if tag in ('debris','last'):
            x = band(x,0.,453.,order=3)
        s.put('Steel','sky.'+tag,at(a),x,level,pan=(side,-side*.8),width=.81,
              edges=(attack*length,release*length),origin='Gate/Joint/Bearing/Mill/Plate/Foundry/Slab')
    for i, (t, length, level, side) in enumerate([
            (25.72,2.682,-33.,.28), (29.1,4.749,-30.,-.36), (32.94,4.26,-27.9,.54),
            (36.07,2.78,-32.6,-.63), (41.83,2.91,-32.2,-.31)]):
        x = pieces(s.rng('edge'+str(i)),length,flake,11.5,(.126,.601),(.118,.374),317.,2180.)
        if i >= 2:
            x = band(x,0.,829. if i == 2 else 610.,order=4)
        s.put('Steel','sky.flex.'+str(i),at(t),x,level,pan=(side,-side*.67),
              width=.94,edges=(.36*length,.41*length),origin='Shackle/Foundry/Mill/Joint/Teeth')
    # Incomplete strikes excite a family of unevenly spaced modes, each
    # response propagated from a different point on a very wide structure.
    for tag,ref,offset,rate,scale,decay,level,pan in [
            ('bend',26.72,2.468,.57,1.27,2.68,-30.6,.29),
            ('seam',29.34,1.712,.461,1.097,3.72,-25.3,-.39),
            ('bearing',32.86,2.243,.356,.818,4.92,-23.5,.17),
            ('relax',37.12,2.93,.471,1.739,3.86,-31.7,-.43),
            ('release',42.38,1.98,.34,1.27,3.31,-29.4,.11)]:
        impulse = take('Joint',offset,.49,rate)
        impulse = fade(band(impulse, 58., 4370.), .077, .26)
        x = resonance(s.rng('metal.'+tag), impulse,scale,decay)
        s.put('Steel','arch.'+tag,at(ref),x,level,pan=(pan,-pan),width=.88,
              edges=(.169,.65),origin='Joint + modes')
    # The lowest flexing modes travel separately beneath the metal's grain.
    s.clip('Steel','arch.core',at(32.92),'Plate',.027,.513,.116,-18.5,
           low=36.,high=1200.,pan=(.11,-.25),edges=(.28,1.32))
    s.clip('Steel','arch.trace',at(34.01),'Gate',.124,.398,.253,-27.2,
           low=136.,high=1710.,pan=(.63,.11),edges=(.517,.829),width=.34)
    s.clip('Steel','arch.snap',at(33.32),'Shackle',1.98,.553,.182,-32.6,
           low=227.,high=1640.,pan=-.29,edges=(.167,1.24))
    # Metal reverberating inside a foundry supplies the first shockwave
    # and the broad release. The two events have no common periodicity.
    wave(s,'arch.takeup',at(26.59)-.546,'Mill',3.419,1.921,.304,-23.1,
         84.,3040.,-.82,.72,(.51,1.64))
    wave(s,'arch.wave',at(30.28)-1.386,'Foundry',7.479,1.644,.241,-18.1,
         88.,3190.,-.72,.61,(1.26,2.7))
    wave(s,'arch.load',at(33.533)-1.064,'Mill',5.152,1.637,.257,-18.6,
         67.,3560.,.81,1.17,(.794,2.55))
    wave(s,'arch.lash',at(32.318),'Foundry',4.7,.365,.312,-25.1,
         117.,3180.,.92,.379,(.148,.75))
    s.ride('Steel', [(0.,0.),(21.57,-.17),(22.95,-11.3),(24.1,-7.2),(26.94,0.),
                     (31.75,.17),(34.73,-.4),(35.08,-8.5),(37.77,-5.61),(40.48,-5.9),(43.,-7.7),
                     (44.,-8.16),(44.74,1.16),(45.,-20.)])


def tail(s):
    """Final fracture. Direct sound arrives just before black, then a single decay."""
    hit = s.cue['black']-.083
    s.clip('Tail','tail.plate',hit-.078,'Plate',.042,.316,.122,-17.4,
           low=60.,high=5290.,pan=-.036,edges=(.043,1.52))
    s.clip('Tail','tail.shear',hit-.025,'Edge',.003,.146,.349,-21.7,
           low=338.,high=6140.,pan=.19,edges=(.026,.367))
    s.clip('Tail','tail.transfer',hit-.191,'Foundry',4.738,.382,.199,-12.1,
           low=53.,high=5340.,pan=-.06,edges=(.122,1.48))
    s.clip('Tail','tail.scale',hit-.065,'Slab',.052,.283,.241,-20.3,
           low=97.,high=2870.,pan=.13,edges=(.041,.83))
    s.clip('Tail','tail.scalelet',hit+.081,'Shackle',2.17,.498,.236,-34.9,
           low=403.,high=1610.,pan=-.29,edges=(.067,1.42))
    s.clip('Tail','tail.grain',hit+.072,'Joint',2.145,.188,.422,-27.3,
           low=104.,high=2810.,pan=-.31,edges=(.051,.31))
    # A very short impulse is played into the same resonant metal heard at
    # the bridge. Its upper modes ring through the first seconds of black.
    impulse = fade(band(take('Foundry',4.763,.209,.662),57.,4930.), .006,.21)
    x = resonance(s.rng('fracture'),impulse,1.17,4.94)
    s.put('Tail','tail.ring',hit-.027,x,-17.3,pan=(.04,-.21),width=.98,
          edges=(.013,1.1),origin='Foundry + modes')
    below = band(take('Roll',1.1,1.79,.652),27.,105.)
    s.put('Tail','tail.sub',hit-.037,below,-13.6,pan=.0,
          edges=(.043,1.88),origin='Roll')


def draw_sky(s):
    pressure(s)
    railing(s)
    overhead(s)
    tail(s)
