"""Independent cross-check of the AM CVn period.

Goals
-----
1. Reproduce the single-term Lomb-Scargle result (expected ~8.77 min).
2. Diagnose harmonic structure: report power at 17.5, 8.77, 4.38 min.
3. Compute the spectral window function to expose aliasing.
4. Recover the *fundamental* period with a multi-harmonic (Fourier) model
   scanned over a grid of fundamental periods, scored by BIC. A non-sinusoidal
   modulation puts power in harmonics, so single-sinusoid LS can latch onto a
   harmonic instead of the fundamental. Multi-harmonic fitting fixes that.

Uses astropy.timeseries.LombScargle (the community-standard implementation,
VanderPlas 2018) and numpy least squares.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from astropy.timeseries import LombScargle

ROOT = Path(__file__).resolve().parents[1]
LC = ROOT / "analysis/project/photometry/AM_CVn_sequence_X42421BZ/differential_light_curve.csv"
OUT = ROOT / "analysis/project/periodograms/AM_CVn_sequence_X42421BZ"
OUT.mkdir(parents=True, exist_ok=True)


def robust_sigma(x):
    med = np.nanmedian(x)
    return 1.4826 * np.nanmedian(np.abs(x - med))


# ---------------------------------------------------------------- load data
df = pd.read_csv(LC)
good = df[df.good.astype(bool) & np.isfinite(df.diff_flux_norm)].sort_values("jd").copy()
t_min = (good.jd.to_numpy(float) - good.jd.min()) * 24 * 60   # minutes from start
y = good.diff_flux_norm.to_numpy(float)
y = y - np.median(y)
dy = np.full_like(y, max(robust_sigma(y), 1e-4))

N = len(y)
baseline = t_min.max() - t_min.min()
cadence = np.median(np.diff(np.sort(t_min)))
print(f"N good points         : {N}")
print(f"baseline              : {baseline:.2f} min")
print(f"median cadence        : {cadence*60:.1f} s  -> pseudo-Nyquist period ~{2*cadence:.2f} min")
print(f"rms of light curve    : {100*np.std(y):.2f} %")
print()

# ---------------------------------------------------------------- single-term LS
# Search a broad period band that covers all candidate harmonics.
pmin, pmax = 2.0, 120.0
ls = LombScargle(t_min, y, dy)  # fit_mean=True by default
freq, power = ls.autopower(
    minimum_frequency=1.0 / pmax,
    maximum_frequency=1.0 / pmin,
    samples_per_peak=20,
)
period = 1.0 / freq
ipk = int(np.argmax(power))
p_peak = period[ipk]
fap_peak = ls.false_alarm_probability(power[ipk])
print("=== Single-term Lomb-Scargle (reproduces the pipeline) ===")
print(f"peak period           : {p_peak:.4f} min")
print(f"peak power            : {power[ipk]:.4f}")
print(f"false-alarm prob.     : {fap_peak:.4g}")
print()

# Power at the named candidate periods
print("=== Single-term power at candidate periods ===")
for cand in [17.5, 17.14, 8.766, 4.38, 4.0]:
    f = 1.0 / cand
    pw = ls.power(f)
    fap = ls.false_alarm_probability(pw)
    print(f"  P = {cand:6.3f} min : power={pw:.4f}  FAP={fap:.4g}")
print()

# Find all local maxima above a threshold to list harmonic peaks
from scipy.signal import argrelmax
loc = argrelmax(power)[0]
loc = loc[np.argsort(power[loc])[::-1]]
print("=== Top single-term peaks (local maxima) ===")
for i in loc[:8]:
    print(f"  P = {period[i]:7.3f} min   power = {power[i]:.4f}   FAP = {ls.false_alarm_probability(power[i]):.4g}")
print()

# ---------------------------------------------------------------- window function
# Spectral window: LS of a constant signal at the same sampling exposes which
# peaks are real vs. sampling aliases.
win = LombScargle(t_min, np.ones_like(y), fit_mean=False, center_data=False)
wf_freq, wf_power = win.autopower(minimum_frequency=1.0 / pmax,
                                  maximum_frequency=1.0 / pmin,
                                  samples_per_peak=20)

# ---------------------------------------------------------------- multi-harmonic fundamental scan
def fit_fourier(t, y, dy, period, n_harm):
    """Least-squares Fourier fit with n_harm harmonics; return (chi2, k, model)."""
    cols = [np.ones_like(t)]
    for h in range(1, n_harm + 1):
        ph = 2 * np.pi * h * t / period
        cols.append(np.sin(ph))
        cols.append(np.cos(ph))
    A = np.column_stack(cols)
    w = 1.0 / dy
    coef, *_ = np.linalg.lstsq(A * w[:, None], y * w, rcond=None)
    model = A @ coef
    chi2 = np.sum(((y - model) / dy) ** 2)
    k = A.shape[1]
    return chi2, k, coef, model

def bic(chi2, k, n):
    return chi2 + k * np.log(n)

# constant-only baseline BIC
chi2_const = np.sum((y / dy) ** 2)
bic_const = bic(chi2_const, 1, N)

print("=== Multi-harmonic fundamental-period scan (recovers the true period) ===")
fund_periods = np.linspace(3.0, 60.0, 20000)
for n_harm in [1, 2, 3]:
    bics = np.empty_like(fund_periods)
    for j, P in enumerate(fund_periods):
        chi2, k, _, _ = fit_fourier(t_min, y, dy, P, n_harm)
        bics[j] = bic(chi2, k, N)
    jbest = int(np.argmin(bics))
    Pbest = fund_periods[jbest]
    print(f"  n_harm={n_harm}:  best fundamental = {Pbest:7.3f} min   "
          f"dBIC vs const = {bics[jbest]-bic_const:+.2f}")
    if n_harm == 2:
        best2_P, best2_bics = Pbest, bics
    if n_harm == 3:
        best3_P, best3_bics = Pbest, bics
print()
print(f"(2x best2 fundamental = {best2_P*1:.3f} min; half = {best2_P/2:.3f} min, "
      f"the single-term LS peak should match a harmonic of the fundamental)")
print()

# ---------------------------------------------------------------- figures
fig, axes = plt.subplots(3, 1, figsize=(9, 11), constrained_layout=True)

ax = axes[0]
ax.plot(period, power, lw=1.0, color="k")
for cand, c in [(17.5, "tab:green"), (8.766, "tab:red"), (4.38, "tab:orange")]:
    ax.axvline(cand, color=c, ls="--", lw=1, label=f"{cand} min")
ax.set_xscale("log")
ax.set_xlabel("Period [min]")
ax.set_ylabel("LS power")
ax.set_title(f"Single-term Lomb-Scargle  (peak {p_peak:.2f} min, FAP {fap_peak:.3g})")
ax.legend(fontsize=8)

ax = axes[1]
ax.plot(1.0 / wf_freq, wf_power, lw=1.0, color="0.4")
ax.set_xscale("log")
ax.set_xlabel("Period [min]")
ax.set_ylabel("window power")
ax.set_title("Spectral window function (sampling-induced structure / aliases)")

ax = axes[2]
ax.plot(fund_periods, best2_bics - bic_const, lw=1.0, color="tab:blue", label="2 harmonics")
ax.plot(fund_periods, best3_bics - bic_const, lw=1.0, color="tab:purple", label="3 harmonics")
ax.axvline(best2_P, color="tab:blue", ls=":", lw=1)
ax.axvline(17.5, color="tab:green", ls="--", lw=1, label="lit. 17.5 min")
ax.set_xlabel("Fundamental period [min]")
ax.set_ylabel("dBIC vs constant  (lower = better)")
ax.set_title("Multi-harmonic fundamental scan")
ax.legend(fontsize=8)
fig.savefig(OUT / "independent_period_check.png", dpi=150)
print(f"figure -> {OUT / 'independent_period_check.png'}")

# ---------------------------------------------------------------- phase folds
def fold_plot(P, fname, n_harm=2):
    chi2, k, coef, _ = fit_fourier(t_min, y, dy, P, n_harm)
    ph = (t_min / P) % 1.0
    tt = np.linspace(0, 1, 400)
    cols = [np.ones_like(tt)]
    for h in range(1, n_harm + 1):
        cols.append(np.sin(2*np.pi*h*tt)); cols.append(np.cos(2*np.pi*h*tt))
    model = np.column_stack(cols) @ coef
    fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
    ax.plot(np.r_[ph, ph+1], 100*np.r_[y, y], ".", ms=4, color="0.5")
    ax.plot(np.r_[tt, tt+1], 100*np.r_[model, model], "-", color="tab:red", lw=2)
    ax.set_xlabel("phase"); ax.set_ylabel("diff flux [%]")
    ax.set_title(f"AM CVn folded at {P:.3f} min ({n_harm}-harmonic fit)")
    fig.savefig(OUT / fname, dpi=150)

fold_plot(best2_P, "fold_fundamental.png", n_harm=2)
fold_plot(p_peak, "fold_singleterm_peak.png", n_harm=1)
fold_plot(17.5, "fold_literature_17p5.png", n_harm=2)
print("phase-fold figures written.")
