"""Figure: the high-gamma signal chain (speechdec/dsp.py) on real sEEG (REPORT.md, section 3).

a  magnitude response of the zero-phase filter cascade: 70-170 Hz band-pass and the two mains-harmonic band-stops
b  power spectral density (Welch) of one channel before and after the cascade
c  ten seconds of word production: the microphone signal, the raw sEEG of one channel, its high-gamma envelope with
   the 50-ms window means that are the decoder's input, and a 0.25-s zoom on the band-passed signal and its envelope
The channel shown is the one whose high-gamma envelope follows the speech energy best over the whole session
(selected for illustration; the decoders use all channels).
Usage: python -m speechdec.dsp_figure <bids_dir> [participant]      -> results/figures/fig_dsp_highgamma.png
"""
import sys
from pathlib import Path

import numpy as np
import scipy.signal
from pynwb import NWBHDF5IO

from speechdec import dsp, paths
from speechdec.plotting import C, INK2, set_style

BIDS = Path(sys.argv[1])
SUB = sys.argv[2] if len(sys.argv) > 2 else "sub-06"
SR, AUDIO_SR, WIN = 1024, 48000, 0.05
plt = set_style(grid=True)

with NWBHDF5IO(str(BIDS / SUB / "ieeg" / f"{SUB}_task-wordProduction_ieeg.nwb"), "r") as io:
    nwb = io.read()
    eeg = nwb.acquisition["iEEG"].data[:].astype(np.float64)
    audio = nwb.acquisition["Audio"].data[:].astype(np.float64)
    words = np.array(nwb.acquisition["Stimulus"].data[:], dtype=str)
audio = audio / np.abs(audio).max()

# high-gamma envelope of every channel; pick the channel that tracks the speech energy best (20 frames / s)
env = dsp.high_gamma_envelope(eeg, SR)
t = np.arange(WIN / 2, min(len(eeg) / SR, len(audio) / AUDIO_SR) - WIN / 2, WIN)
hg = dsp.window_mean(env, SR, t, WIN)
energy = np.log(dsp.window_mean(audio[:, None] ** 2, AUDIO_SR, t, WIN)[:, 0] + 1e-8)
z = lambda a: (a - a.mean(0)) / a.std(0)  # noqa: E731
r = (z(hg) * z(energy)[:, None]).mean(0)
ch = int(np.argmax(r))
print(f"{SUB}: {eeg.shape[1]} channels, {len(eeg) / SR:.0f} s; channel {ch} follows the speech energy best (r = {r[ch]:.2f})")

raw = scipy.signal.detrend(eeg[:, ch])
band = raw
sos_all = dsp.high_gamma_filters(SR)
for sos in sos_all:
    band = scipy.signal.sosfiltfilt(sos, band)

fig = plt.figure(figsize=(13, 7.6))
gs = fig.add_gridspec(4, 2, width_ratios=[1, 1.5], hspace=0.62, wspace=0.2)

# a: zero-phase filtering applies every filter twice, so the effective magnitude response is |H|^2
ax = fig.add_subplot(gs[:2, 0])
f = np.linspace(0, 260, 4000)
h = np.prod([np.abs(scipy.signal.sosfreqz(sos, worN=f, fs=SR)[1]) for sos in sos_all], 0) ** 2
ax.plot(f, 20 * np.log10(np.maximum(h, 1e-6)), color=C[0], lw=2)
ax.set_ylim(-90, 8); ax.set_xlim(0, 260)
ax.set_ylabel("gain (dB)"); ax.set_xlabel("frequency (Hz)")
ax.set_title("a  Filter cascade (zero-phase): band-pass + two band-stops", loc="left", fontsize=10)

# b: Welch PSD, 2-s Hann segments
ax = fig.add_subplot(gs[2:, 0])
for sig, lab, col in ((raw, "raw sEEG", INK2), (band, "after the filter cascade", C[0])):
    ff, p = scipy.signal.welch(sig, fs=SR, nperseg=2 * SR)
    ax.semilogy(ff, p, color=col, lw=1.6, label=lab)
ax.set_xlim(0, 260); ax.set_ylim(1e-4, None)
ax.set_xlabel("frequency (Hz)"); ax.set_ylabel("power spectral density (µV² / Hz)")
ax.set_title("b  Power spectrum of one channel (Welch)", loc="left", fontsize=10); ax.legend(fontsize=8)

# c: ten seconds from the 11th trial of the session on (fixed, not selected), and a 0.25-s zoom
on = np.nonzero((words != "") & (np.r_[True, words[1:] != words[:-1]]))[0]
DUR = 10
t0 = on[10] / SR - 0.5
i0, n = int(t0 * SR), int(DUR * SR)
tt = np.arange(n) / SR
axs = [fig.add_subplot(gs[k, 1]) for k in range(4)]
ta = np.arange(int(DUR * AUDIO_SR)) / AUDIO_SR
axs[0].plot(ta, audio[int(t0 * AUDIO_SR):int(t0 * AUDIO_SR) + len(ta)], color=INK2, lw=0.4)
axs[0].set_title(f"c  Ten seconds of word production, {SUB}, channel {ch}: microphone", loc="left", fontsize=10)
axs[0].set_ylabel("audio (a.u.)")
axs[1].plot(tt, raw[i0:i0 + n], color=INK2, lw=0.5)
axs[1].set_title("raw sEEG (1024 Hz)", loc="left", fontsize=10); axs[1].set_ylabel("µV")
tf = np.arange(WIN / 2, DUR, WIN)
axs[2].plot(tt, env[i0:i0 + n, ch], color=INK2, lw=0.4, alpha=0.55, label="Hilbert envelope")
axs[2].plot(tf, dsp.window_mean(env[i0:i0 + n, ch:ch + 1], SR, tf, WIN)[:, 0], color=C[0], lw=1.8,
            label="50-ms window means (decoder input)")
axs[2].set_title("high-gamma amplitude", loc="left", fontsize=10); axs[2].set_ylabel("µV")
axs[2].set_xlabel("time (s)"); axs[2].legend(fontsize=8, ncol=2, loc="lower right", bbox_to_anchor=(1, 0.98))
for a_ in axs[:3]:
    a_.set_xlim(0, DUR)
for a_ in axs[:2]:
    a_.tick_params(labelbottom=False)
peak = int(np.argmax(env[i0:i0 + n, ch]))                    # zoom on the largest envelope peak of the excerpt
z0 = max(0, peak - SR // 8)
zt = np.arange(z0, z0 + SR // 4)
axs[3].plot(zt / SR, band[i0 + zt], color=INK2, lw=0.9, label="band-passed signal")
axs[3].plot(zt / SR, env[i0 + zt, ch], color=C[0], lw=1.8, label="Hilbert envelope = |analytic signal|")
axs[3].set_xlim(zt[0] / SR, zt[-1] / SR)
axs[3].set_title("zoom, 0.25 s", loc="left", fontsize=10)
axs[3].set_ylabel("µV"); axs[3].set_xlabel("time (s)")
axs[3].legend(fontsize=8, ncol=2, loc="lower right", bbox_to_anchor=(1, 0.98))

out = paths.RESULTS / "figures"; out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / "fig_dsp_highgamma.png", bbox_inches="tight")
print("wrote", out / "fig_dsp_highgamma.png")
