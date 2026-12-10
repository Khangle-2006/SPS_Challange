"""Coherent pulse and color measurements from three simultaneously observed facial sites."""
from functools import lru_cache

import numpy as np
from scipy.signal import detrend
from scipy.signal.windows import dpss


FS = 15
FREQ = np.fft.rfftfreq(1024, 1 / FS)
HEART = (FREQ >= .7) & (FREQ <= 3)
BPM = FREQ[HEART] * 60


@lru_cache(maxsize=32)
def tapers(n):
    return dpss(n, NW=2, Kmax=3, sym=False)


def spectrum(x):
    # Output axes are tapers, frequencies, regions, components.
    return np.fft.rfft(tapers(len(x))[:, :, None, None] * x[None], 1024, axis=1)


def oxygen_features(spec, pulses, center):
    band = abs(FREQ - center) <= .12
    h, g = spec[:, band], pulses[:, band]
    h = h.reshape(-1, 3, 3)
    g = g.reshape(-1, 3, 1)
    # For each channel measure coherent power, fraction and phase at the target.
    common = h.mean(axis=1)
    coherence = np.mean(abs(common) / np.maximum(abs(h).mean(axis=1), 1e-8), axis=0)
    common_power = (abs(common)**2).mean(axis=0)
    powers = (abs(h)**2).mean(axis=(0,1))
    coh = np.maximum(.001 * powers, (3 * common_power-powers)/2)
    ratios = lambda p: np.log((p[[0,2]] + 1e-10)/(p[1] + 1e-10))
    unit = g.mean(axis=1)
    cross = (np.conj(unit) * common).mean(axis=0)
    norm = np.sqrt((abs(unit)**2).mean() * common_power).clip(1e-10)
    return np.r_[ratios(coh)/2, ratios(powers)/2, coherence, (cross/norm).real,
                 (cross/norm).imag, np.log10(np.maximum(coh[1],1e-10))]


def measure(times, rgb, valid, end, duration):
    q = np.arange(max(0., end-duration), end-1e-6, 1 / FS)
    lo = np.searchsorted(times, q[0], side='left')
    hi = np.searchsorted(times, end, side='right')
    t, colors = times[lo:hi], rgb[lo:hi, :3]
    ok = valid[lo:hi] & np.isfinite(colors).all((1,2)) & (colors > 1).all((1,2))
    t, colors = t[ok], colors[ok]
    if len(t)<30 or np.diff(np.r_[q[0],t,end]).max()>.50 or (t[-1]-t[0])<.85*(q[-1]-q[0]):
        return None
    x = np.stack([np.interp(q,t,u) for u in colors.reshape(len(t),9).T],axis=-1).reshape(len(q),3,3)
    dc = x.mean(axis=0)
    ac = detrend(np.log(np.maximum(x,1)),axis=0)
    # Winsorization reduces the contribution of intermittent tracking and compression impulses.
    med = np.median(ac,axis=0)
    bound = np.maximum(.0005, 6 * 1.4826 * np.median(abs(ac-med),axis=0))
    ac = np.clip(ac,med-bound,med+bound)
    u = ac[:,:,1] - ac[:,:,2]
    v = -2 * ac[:,:,0] + ac[:,:,1] + ac[:,:,2]
    pos = u + (u.std(axis=0)/np.maximum(v.std(axis=0),1e-8))*v
    p = spectrum(pos[:,:,None])[:,:,:,0]
    c = spectrum(ac)
    # Subtract spatially incoherent power. All three regions share signs by construction.
    power = (abs(p)**2).mean(axis=0)
    norm = np.median(power[HEART],axis=0).clip(1e-9)
    h = p / np.sqrt(norm)[None,None,:]
    total = (abs(h)**2).mean(axis=(0,2))
    common = (abs(h.mean(axis=2))**2).mean(axis=0)
    coherent = np.maximum(.025*total,(3*common-total)/2)
    magnitude = np.log(np.maximum(coherent[HEART],1e-9))
    density = np.exp(magnitude-magnitude.max())
    peak = np.argmax(magnitude)
    freq = FREQ[HEART][peak]
    concentration = density[abs(BPM-60*freq)<7.5].sum()/max(density.sum(),1e-9)
    agree = np.mean(abs(60*freq-BPM[np.argmax(power[HEART], axis=0)])<9.)
    main = oxygen_features(c,p[:,:,:,None],freq)
    displaced = oxygen_features(c,p[:,:,:,None],freq+.55)
    chrom = np.log(dc[:,[0,2]] / dc[:,[1]])
    color = np.r_[np.mean(chrom,axis=0), chrom[0]-chrom[1:].mean(axis=0),
                  np.abs(chrom[1]-chrom[2]), np.log(np.mean(dc[:,1]))]
    return magnitude, concentration, agree, main, displaced, color
