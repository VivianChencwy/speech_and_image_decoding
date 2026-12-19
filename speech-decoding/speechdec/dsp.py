"""Signal-processing building blocks (REPORT.md, section 3).

High-gamma extraction for raw intracranial recordings, as in Verwoert et al. 2022:

  linear detrend
  -> zero-phase IIR band-pass 70-170 Hz        (4th-order Butterworth design, applied forward and backward)
  -> zero-phase IIR band-stops 98-102 and 148-152 Hz   (harmonics of the 50-Hz mains inside the band)
  -> magnitude of the analytic signal (Hilbert transform) = instantaneous amplitude envelope
  -> mean over a short window centred on each output frame (a moving-average low-pass + decimation)
"""
import numpy as np
import scipy.fftpack
import scipy.signal

HG_BAND = (70.0, 170.0)
LINE_NOTCHES = ((98.0, 102.0), (148.0, 152.0))


def high_gamma_filters(sr, band=HG_BAND, notches=LINE_NOTCHES, order=4):
    """Second-order sections of the band-pass and the band-stop filters, in the order they are applied."""
    sos = [scipy.signal.iirfilter(order, [f / (sr / 2) for f in band], btype="bandpass", output="sos")]
    sos += [scipy.signal.iirfilter(order, [f / (sr / 2) for f in n], btype="bandstop", output="sos") for n in notches]
    return sos


def high_gamma_envelope(x, sr, band=HG_BAND, notches=LINE_NOTCHES):
    """x [samples, channels] -> band-limited amplitude envelope at the input rate."""
    x = scipy.signal.detrend(x, axis=0)
    for sos in high_gamma_filters(sr, band, notches):
        x = scipy.signal.sosfiltfilt(sos, x, axis=0)
    return np.abs(scipy.signal.hilbert(x, scipy.fftpack.next_fast_len(len(x)), axis=0)[:len(x)])


def window_mean(env, sr, t_centres, win=0.05):
    """Mean of env [samples, channels] over a `win`-second window centred on each time in t_centres (s)."""
    cs = np.concatenate([np.zeros((1, env.shape[1])), np.cumsum(env, 0)])
    a = np.clip(np.round((t_centres - win / 2) * sr).astype(int), 0, len(env) - 1)
    b = np.clip(np.round((t_centres + win / 2) * sr).astype(int), a + 1, len(env))
    return (cs[b] - cs[a]) / (b - a)[:, None]


def high_gamma(x, sr, t_centres, win=0.05):
    """Raw recording [samples, channels] at `sr` Hz -> high-gamma feature frames [len(t_centres), channels]."""
    return window_mean(high_gamma_envelope(x, sr), sr, t_centres, win)
