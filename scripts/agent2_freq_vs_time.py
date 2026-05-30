"""AM CVn period: frequency-domain (Lomb-Scargle) vs time-domain (delta chi^2) -- rigorous comparison.

Determines the AM CVn modulation period TWO independent ways and proves they are the
same calculation in different clothing (VanderPlas 2018: Lomb-Scargle IS a weighted
least-squares sinusoid fit).

METHOD A -- FREQUENCY DOMAIN (astropy.timeseries.LombScargle)
    * single-term LS (nterms=1): latches onto the double-hump 1st harmonic (~8.77 min)
    * multi-term LS (nterms=2,3): fundamental + harmonics -> pulls peak to the
      true fundamental (~17.6 min)
    * peak periods + false-alarm probabilities for all three
    * wild/residual bootstrap (times FIXED so the spectral window is preserved) of the
      nterms=2 best period -> bootstrap period distribution.

METHOD B -- TIME DOMAIN (delta chi^2 sine scan)
    * fine grid of trial periods; at each, weighted-LSQ fit of
        (i)  a single sinusoid                 -> expected to latch ~8.77 min harmonic
        (ii) a 2-harmonic Fourier model        -> expected ~17.6 min fundamental
      using diff_flux_err_recal as the weights.
    * delta chi^2 = chi^2(constant) - chi^2(sine); best period maximizes delta chi^2.
    * wild bootstrap (times fixed) of the 2-harmonic best period.

EQUIVALENCE CHECK
    * numerically verify single-term LS power == normalized time-domain delta chi^2
      (single-sine), and nterms=2 LS == 2-harmonic delta chi^2, on a common period grid.

Outputs (under analysis/project/periodograms/AM_CVn_sequence_X42421BZ/):
    agent2_freq_vs_time.png        -- LS power & delta chi^2 overlaid vs period
    agent2_freq_vs_time_results.csv -- the 4-variant period+uncertainty table

Self-contained and re-runnable:  python3 scripts/agent2_freq_vs_time.py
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
from scipy.optimize import minimize_scalar
from scipy.signal import argrelmax

rng = np.random.default_rng(20260529)

ROOT = Path(__file__).resolve().parents[1]
LC = ROOT / "analysis/project/photometry/AM_CVn_sequence_X42421BZ/differential_light_curve_recal.csv"
OUT = ROOT / "analysis/project/periodograms/AM_CVn_sequence_X42421BZ"
OUT.mkdir(parents=True, exist_ok=True)

# search band & bootstrap configuration -----------------------------------
PMIN, PMAX = 2.0, 120.0          # broad band covering all candidate harmonics
SPP = 30                          # samples per peak for the dense LS/time grids
NBOOT = 2000                      # wild-bootstrap replicates per method
# fundamental refinement band (the fundamental sits at ~17.6 min)
FUND_LO, FUND_HI = 13.0, 24.0
# single-sinusoid refinement band (latches to the ~8.77 min harmonic)
HARM_LO, HARM_HI = 6.0, 12.0

# ---------------------------------------------------------------- load data
df = pd.read_csv(LC)
good = df[df.good.astype(bool) & np.isfinite(df.diff_flux_norm)].sort_values("jd").copy()
t = (good.jd.to_numpy(float) - good.jd.min()) * 24 * 60        # minutes from start
y_raw = good.diff_flux_norm.to_numpy(float)
# recalibrated per-point error converted to diff_flux_norm units (see task brief)
scale = (good.diff_flux_norm / good.diff_flux).to_numpy(float)
dy = good.diff_flux_err_recal.to_numpy(float) * scale          # 1-sigma on diff_flux_norm
ymed = np.median(y_raw)
y = y_raw - ymed                                               # mean-subtracted flux
N = len(y)
baseline = t.max() - t.min()
cadence = np.median(np.diff(np.sort(t)))

print("=" * 72)
print("AM CVn period  --  frequency-domain vs time-domain comparison")
print("=" * 72)
print(f"N good points          : {N}")
print(f"baseline               : {baseline:.2f} min")
print(f"median cadence         : {cadence*60:.1f} s   (pseudo-Nyquist P ~ {2*cadence:.2f} min)")
print(f"median error bar        : {100*np.median(dy):.3f} %  (recalibrated)")
print(f"rms of light curve     : {100*np.std(y):.3f} %")
print()


# =============================================================== helpers
def design_matrix(period, n_harm, tt):
    """Fourier design matrix with a floating mean (1 + n_harm sin/cos pairs)."""
    cols = [np.ones_like(tt)]
    w = 2 * np.pi / period
    for h in range(1, n_harm + 1):
        cols.append(np.sin(h * w * tt))
        cols.append(np.cos(h * w * tt))
    return np.column_stack(cols)


def wlsq_chi2(period, n_harm, yy, ww_inv):
    """Weighted-LSQ Fourier fit at fixed period. Returns (chi2, coef, model).
    ww_inv is 1/sigma (the weights), yy the data."""
    A = design_matrix(period, n_harm, t)
    Aw = A * ww_inv[:, None]
    coef, *_ = np.linalg.lstsq(Aw, yy * ww_inv, rcond=None)
    model = A @ coef
    chi2 = float(np.sum(((yy - model) * ww_inv) ** 2))
    return chi2, coef, model


def best_period_chi2(n_harm, yy, ww_inv, lo, hi, ngrid=400):
    """Profile chi^2 over a period band: dense-grid scan for the GLOBAL minimum,
    then a narrow local Brent refinement around it. The grid seed is essential --
    a plain bounded Brent can latch onto a secondary local minimum (e.g. the
    9.79 min sidelobe instead of the true 8.76 min single-sine peak)."""
    grid = np.linspace(lo, hi, ngrid)
    chi2g = np.array([wlsq_chi2(P, n_harm, yy, ww_inv)[0] for P in grid])
    jb = int(np.argmin(chi2g))
    p0 = grid[jb]
    step = (hi - lo) / (ngrid - 1)
    res = minimize_scalar(lambda P: wlsq_chi2(P, n_harm, yy, ww_inv)[0],
                          bounds=(max(lo, p0 - 2 * step), min(hi, p0 + 2 * step)),
                          method="bounded", options={"xatol": 1e-5})
    return float(res.x)


w_inv = 1.0 / dy                                  # weights = 1/sigma
# weighted constant-only baseline chi^2 (floating mean)
cbar = np.sum(y * w_inv ** 2) / np.sum(w_inv ** 2)
chi2_const = float(np.sum(((y - cbar) * w_inv) ** 2))

# common dense period grid for both domains (frequency-uniform, as LS prefers)
df_freq = 1.0 / (SPP * baseline)
freq_grid = np.arange(1.0 / PMAX, 1.0 / PMIN, df_freq)
period_grid = 1.0 / freq_grid


# =============================================================== METHOD A: Lomb-Scargle
print("-" * 72)
print("METHOD A  --  Lomb-Scargle (frequency domain)")
print("-" * 72)

ls_results = {}
ls_power = {}
for nt in (1, 2, 3):
    ls = LombScargle(t, y, dy, nterms=nt, center_data=True, fit_mean=True)
    power = ls.power(freq_grid)
    ipk = int(np.argmax(power))
    p_peak = period_grid[ipk]
    # refine the peak with a bounded search on this nterms model (chi^2 of LS model)
    try:
        fap = float(ls.false_alarm_probability(power[ipk]))
    except Exception:
        fap = np.nan
    ls_results[nt] = dict(period=p_peak, power=float(power[ipk]), fap=fap)
    ls_power[nt] = power
    print(f"  nterms={nt}:  peak P = {p_peak:8.4f} min   power = {power[ipk]:.4f}   FAP = {fap:.3g}")

# list top single-term local maxima to show harmonic structure
loc = argrelmax(ls_power[1])[0]
loc = loc[np.argsort(ls_power[1][loc])[::-1]]
print("  single-term top local maxima (period[min], power):")
for i in loc[:5]:
    print(f"      {period_grid[i]:8.4f}   {ls_power[1][i]:.4f}")

# LS power at named candidate periods (single-term)
ls1 = LombScargle(t, y, dy, nterms=1)
print("  single-term power at candidates:")
for cand in (17.59, 8.766, 4.38):
    print(f"      P={cand:7.3f} min -> power {ls1.power(1.0/cand):.4f}")
print()

# ---- Wild/residual bootstrap of the nterms=2 LS period (TIMES FIXED) ----
# Build the in-sample nterms=2 model as the bootstrap "signal".
ls2 = LombScargle(t, y, dy, nterms=2, center_data=True, fit_mean=True)
p2_best = ls_results[2]["period"]
# refine p2_best by a fine local search of LS power around the grid peak
def neg_ls2_power(P):
    return -float(ls2.power(1.0 / P))
res2 = minimize_scalar(neg_ls2_power, bounds=(FUND_LO, FUND_HI), method="bounded",
                       options={"xatol": 1e-4})
p2_best = float(res2.x)
model2 = ls2.model(t, 1.0 / p2_best)              # astropy LS model at the best freq
resid2 = y - model2

print("  wild bootstrap of nterms=2 LS period (times fixed, sign-flip residuals)...")
P_bs_A = np.empty(NBOOT)
for b in range(NBOOT):
    eta = rng.choice([-1.0, 1.0], size=N)        # Rademacher sign flips
    yb = model2 + resid2 * eta
    lsb = LombScargle(t, yb, dy, nterms=2, center_data=True, fit_mean=True)
    pwb = lsb.power(freq_grid)
    # restrict to the fundamental band, then refine
    band = (period_grid >= FUND_LO) & (period_grid <= FUND_HI)
    p0 = period_grid[band][int(np.argmax(pwb[band]))]
    rb = minimize_scalar(lambda P: -float(lsb.power(1.0 / P)),
                         bounds=(max(FUND_LO, p0 - 1.5), min(FUND_HI, p0 + 1.5)),
                         method="bounded", options={"xatol": 1e-4})
    P_bs_A[b] = float(rb.x)

# ---- Wild/residual bootstrap of the nterms=1 LS period (TIMES FIXED) ----
# Genuine astropy LombScargle(nterms=1) bootstrap (the task asks for both
# nterms=1 and nterms=2). Single-term LS latches to the ~8.77 min harmonic, so
# the bootstrap signal+residuals are built from the nterms=1 model and the peak
# is re-found in the harmonic band each replicate.
ls1m = LombScargle(t, y, dy, nterms=1, center_data=True, fit_mean=True)
# grid-seed the harmonic-band peak (a bare bounded Brent latches onto the 9.79 min
# sidelobe instead of the true 8.76 min single-term peak), then refine.
_hg = np.linspace(HARM_LO, HARM_HI, 400)
_hstep = (HARM_HI - HARM_LO) / (len(_hg) - 1)
_p0 = _hg[int(np.argmax(ls1m.power(1.0 / _hg)))]
res1 = minimize_scalar(lambda P: -float(ls1m.power(1.0 / P)),
                       bounds=(max(HARM_LO, _p0 - 2 * _hstep), min(HARM_HI, _p0 + 2 * _hstep)),
                       method="bounded", options={"xatol": 1e-5})
p1_ls_best = float(res1.x)
model1_ls = ls1m.model(t, 1.0 / p1_ls_best)
resid1_ls = y - model1_ls
# Use a dense harmonic-band grid (matching the time-domain single-sine peak finder)
# so the two provably-equivalent statistics are compared on an identical footing:
# global argmax in [HARM_LO, HARM_HI] then a tight local Brent refinement.
print("  wild bootstrap of nterms=1 LS period (times fixed, sign-flip residuals)...")
harm_grid = np.linspace(HARM_LO, HARM_HI, 400)
harm_step = (HARM_HI - HARM_LO) / (len(harm_grid) - 1)
P_bs_A_n1 = np.empty(NBOOT)
for b in range(NBOOT):
    eta = rng.choice([-1.0, 1.0], size=N)
    yb = model1_ls + resid1_ls * eta
    lsb = LombScargle(t, yb, dy, nterms=1, center_data=True, fit_mean=True)
    pwb = lsb.power(1.0 / harm_grid)
    p0 = harm_grid[int(np.argmax(pwb))]
    rb = minimize_scalar(lambda P: -float(lsb.power(1.0 / P)),
                         bounds=(max(HARM_LO, p0 - 2 * harm_step),
                                 min(HARM_HI, p0 + 2 * harm_step)),
                         method="bounded", options={"xatol": 1e-5})
    P_bs_A_n1[b] = float(rb.x)


# =============================================================== METHOD B: time-domain delta chi^2
print("-" * 72)
print("METHOD B  --  time-domain delta chi^2 sine scan")
print("-" * 72)

dchi2_1 = np.empty_like(period_grid)   # single sinusoid
dchi2_2 = np.empty_like(period_grid)   # 2-harmonic Fourier
for j, P in enumerate(period_grid):
    dchi2_1[j] = chi2_const - wlsq_chi2(P, 1, y, w_inv)[0]
    dchi2_2[j] = chi2_const - wlsq_chi2(P, 2, y, w_inv)[0]

# single-sine best period (latches to harmonic) -- refine in the harmonic band
j1 = int(np.argmax(dchi2_1))
p1_grid = period_grid[j1]
p1_best = best_period_chi2(1, y, w_inv, HARM_LO, HARM_HI)
# 2-harmonic best period (fundamental) -- refine in the fundamental band
j2_band = (period_grid >= FUND_LO) & (period_grid <= FUND_HI)
p2_grid = period_grid[j2_band][int(np.argmax(dchi2_2[j2_band]))]
p2td_best = best_period_chi2(2, y, w_inv, FUND_LO, FUND_HI)

chi2_1 = wlsq_chi2(p1_best, 1, y, w_inv)[0]
chi2_2 = wlsq_chi2(p2td_best, 2, y, w_inv)[0]
print(f"  single sinusoid : best P = {p1_best:8.4f} min  "
      f"(grid peak {p1_grid:.3f})   chi2={chi2_1:.2f}  dchi2={chi2_const-chi2_1:.2f}")
print(f"  2-harmonic      : best P = {p2td_best:8.4f} min  "
      f"(grid peak {p2_grid:.3f})   chi2={chi2_2:.2f}  dchi2={chi2_const-chi2_2:.2f}")
print(f"  chi2(constant)  = {chi2_const:.2f}   (N={N})")
print()

# ---- Wild bootstrap of the 2-harmonic time-domain period (TIMES FIXED) ----
_, coef2td, model2td = wlsq_chi2(p2td_best, 2, y, w_inv)
resid2td = y - model2td
print("  wild bootstrap of 2-harmonic time-domain period (times fixed)...")
P_bs_B = np.empty(NBOOT)
for b in range(NBOOT):
    eta = rng.choice([-1.0, 1.0], size=N)
    yb = model2td + resid2td * eta
    P_bs_B[b] = best_period_chi2(2, yb, w_inv, FUND_LO, FUND_HI)

# also bootstrap the single-sine harmonic period for completeness
_, coef1, model1 = wlsq_chi2(p1_best, 1, y, w_inv)
resid1 = y - model1
P_bs_A1 = np.empty(NBOOT)   # single-sine wild bootstrap (harmonic)
for b in range(NBOOT):
    eta = rng.choice([-1.0, 1.0], size=N)
    yb = model1 + resid1 * eta
    P_bs_A1[b] = best_period_chi2(1, yb, w_inv, HARM_LO, HARM_HI)


# =============================================================== bootstrap summaries
def summ(arr):
    lo95, lo68, med, hi68, hi95 = np.percentile(arr, [2.5, 16, 50, 84, 97.5])
    return dict(median=med, sigma_lo=med - lo68, sigma_hi=hi68 - med,
                ci95_lo=lo95, ci95_hi=hi95, std=float(np.std(arr)))

s_A2 = summ(P_bs_A)      # LS nterms=2 fundamental
s_A1ls = summ(P_bs_A_n1) # LS nterms=1 harmonic (genuine astropy LS bootstrap)
s_B2 = summ(P_bs_B)      # time-domain 2-harmonic fundamental
s_A1 = summ(P_bs_A1)     # single-sine time-domain harmonic

print("-" * 72)
print("BOOTSTRAP PERIOD DISTRIBUTIONS  (wild bootstrap, times fixed)")
print("-" * 72)
for name, s in [("LS nterms=1 (harmonic)   ", s_A1ls),
                ("LS nterms=2 (fundamental)", s_A2),
                ("time-domain single-sine  ", s_A1),
                ("time-domain 2-harmonic   ", s_B2)]:
    print(f"  {name}: {s['median']:.3f}  (+{s['sigma_hi']:.3f}/-{s['sigma_lo']:.3f} 1sig)  "
          f"[{s['ci95_lo']:.3f}, {s['ci95_hi']:.3f}] 95%  std={s['std']:.3f}")
print()


# =============================================================== EQUIVALENCE CHECK
# VanderPlas 2018: LS power = (chi2_const - chi2_model) / chi2_const  (normalized model).
# So time-domain delta chi^2, divided by chi2_const, must equal LS power point-for-point.
print("-" * 72)
print("EQUIVALENCE CHECK  --  LS power  vs  (delta chi^2)/chi2_const")
print("-" * 72)
# astropy normalization='standard' => power = 1 - chi2_model/chi2_ref.
# With our floating-mean (fit_mean=True) weighted fit, chi2_ref = chi2_const.
norm_dchi2_1 = dchi2_1 / chi2_const
norm_dchi2_2 = dchi2_2 / chi2_const
max_abs_1 = float(np.max(np.abs(ls_power[1] - norm_dchi2_1)))
max_abs_2 = float(np.max(np.abs(ls_power[2] - norm_dchi2_2)))
print(f"  nterms=1 vs single-sine: max|LS - dchi2/chi2_const| = {max_abs_1:.3e}")
print(f"  nterms=2 vs 2-harmonic : max|LS - dchi2/chi2_const| = {max_abs_2:.3e}")
print(f"  -> single-term LS and single-sine time scan agree to {max_abs_1:.1e}")
print(f"  -> nterms=2 LS and 2-harmonic time scan agree to {max_abs_2:.1e}")
# peak-period agreement
print(f"  peak-period agreement (single): LS {ls_results[1]['period']:.4f} vs "
      f"TD {p1_best:.4f} min  (delta {abs(ls_results[1]['period']-p1_best):.4f})")
print(f"  peak-period agreement (2-term): LS {p2_best:.4f} vs "
      f"TD {p2td_best:.4f} min  (delta {abs(p2_best-p2td_best):.4f})")
print()


# =============================================================== RESULTS TABLE / CSV
rows = [
    dict(method="A_LS_nterms1", domain="frequency", model="single sinusoid",
         period_min=ls_results[1]["period"], err_lo=s_A1ls["sigma_lo"], err_hi=s_A1ls["sigma_hi"],
         ci95_lo=s_A1ls["ci95_lo"], ci95_hi=s_A1ls["ci95_hi"], boot_std=s_A1ls["std"],
         power_or_dchi2=ls_results[1]["power"], fap=ls_results[1]["fap"],
         note="latches to 1st harmonic (double hump)"),
    dict(method="A_LS_nterms2", domain="frequency", model="fundamental+2harm",
         period_min=p2_best, err_lo=s_A2["sigma_lo"], err_hi=s_A2["sigma_hi"],
         ci95_lo=s_A2["ci95_lo"], ci95_hi=s_A2["ci95_hi"], boot_std=s_A2["std"],
         power_or_dchi2=ls_results[2]["power"], fap=ls_results[2]["fap"],
         note="recovers fundamental"),
    dict(method="A_LS_nterms3", domain="frequency", model="fundamental+3harm",
         period_min=ls_results[3]["period"], err_lo=np.nan, err_hi=np.nan,
         ci95_lo=np.nan, ci95_hi=np.nan, boot_std=np.nan,
         power_or_dchi2=ls_results[3]["power"], fap=ls_results[3]["fap"],
         note="fundamental (3rd-harm check)"),
    dict(method="B_TD_single_sine", domain="time", model="single sinusoid",
         period_min=p1_best, err_lo=s_A1["sigma_lo"], err_hi=s_A1["sigma_hi"],
         ci95_lo=s_A1["ci95_lo"], ci95_hi=s_A1["ci95_hi"], boot_std=s_A1["std"],
         power_or_dchi2=chi2_const - chi2_1, fap=np.nan,
         note="latches to 1st harmonic (== LS nterms=1)"),
    dict(method="B_TD_2harmonic", domain="time", model="fundamental+2harm",
         period_min=p2td_best, err_lo=s_B2["sigma_lo"], err_hi=s_B2["sigma_hi"],
         ci95_lo=s_B2["ci95_lo"], ci95_hi=s_B2["ci95_hi"], boot_std=s_B2["std"],
         power_or_dchi2=chi2_const - chi2_2, fap=np.nan,
         note="recovers fundamental (== LS nterms=2)"),
]
res_df = pd.DataFrame(rows)
csv_path = OUT / "agent2_freq_vs_time_results.csv"
res_df.to_csv(csv_path, index=False)
print(f"results CSV -> {csv_path}")
print(res_df[["method", "period_min", "err_lo", "err_hi", "ci95_lo", "ci95_hi"]].to_string(index=False))
print()


# =============================================================== FIGURE (3 panels)
# (i)  single- vs multi-term LS periodograms
# (ii) time-domain delta chi^2 vs period (single sine & 2-harmonic)
# (iii) overlaid bootstrap period histograms from both methods
fig, axes = plt.subplots(3, 1, figsize=(10, 13), constrained_layout=True)

# --- (i) single- vs multi-term Lomb-Scargle periodograms ---
ax = axes[0]
ax.plot(period_grid, ls_power[1], color="tab:blue", lw=1.4, label="LS nterms=1 (single term)")
ax.plot(period_grid, ls_power[2], color="tab:red", lw=1.4, label="LS nterms=2 (multi-term)")
ax.plot(period_grid, ls_power[3], color="tab:purple", lw=1.0, alpha=0.8,
        label="LS nterms=3 (multi-term)")
ax.axvline(8.766, color="tab:orange", ls="-.", lw=1.1, alpha=0.9,
           label="harmonic 8.77 min")
ax.axvline(17.59, color="tab:green", ls="-.", lw=1.1, alpha=0.9,
           label="fundamental 17.59 min")
ax.scatter([ls_results[1]["period"]], [ls_results[1]["power"]], color="tab:blue",
           zorder=5, s=35, edgecolor="k")
ax.scatter([p2_best], [ls_results[2]["power"]], color="tab:red",
           zorder=5, s=35, edgecolor="k")
ax.set_xscale("log")
ax.set_xlabel("Period [min]")
ax.set_ylabel("Lomb-Scargle power")
ax.set_title("(i) Single-term vs multi-term Lomb-Scargle periodograms\n"
             "single-term peaks at 8.77 min harmonic; multi-term peaks at 17.6 min fundamental")
ax.legend(fontsize=8, ncol=2, loc="upper right")
ax.set_xlim(PMIN, PMAX)

# --- (ii) time-domain delta chi^2 vs period (single sine & 2-harmonic) ---
ax = axes[1]
ax.plot(period_grid, dchi2_1, color="tab:blue", lw=1.4, label=r"single sinusoid $\Delta\chi^2$")
ax.plot(period_grid, dchi2_2, color="tab:red", lw=1.4, label=r"2-harmonic $\Delta\chi^2$")
ax.axvline(p1_best, color="tab:orange", ls="-.", lw=1.1,
           label=f"single-sine best {p1_best:.2f} min (harmonic)")
ax.axvline(p2td_best, color="tab:green", ls="-.", lw=1.1,
           label=f"2-harmonic best {p2td_best:.2f} min (fundamental)")
ax.scatter([p1_best], [chi2_const - chi2_1], color="tab:blue", zorder=5, s=35, edgecolor="k")
ax.scatter([p2td_best], [chi2_const - chi2_2], color="tab:red", zorder=5, s=35, edgecolor="k")
ax.set_xscale("log")
ax.set_xlabel("Period [min]")
ax.set_ylabel(r"$\Delta\chi^2 = \chi^2_{\rm const} - \chi^2_{\rm model}$")
ax.set_title("(ii) Time-domain $\\Delta\\chi^2$ vs period (weighted LSQ sine fits)\n"
             "single sine peaks at the 8.77 min harmonic; 2-harmonic peaks at the 17.6 min fundamental")
ax.legend(fontsize=8, loc="upper right")
ax.set_xlim(PMIN, PMAX)

# --- (iii) overlaid bootstrap period histograms from both methods ---
ax = axes[2]
bins_fund = np.linspace(16.8, 18.4, 45)
bins_harm = np.linspace(8.4, 9.1, 30)
ax.hist(P_bs_A, bins=bins_fund, color="tab:red", alpha=0.55, density=True,
        label=f"LS nterms=2 (fund.)  {s_A2['median']:.2f}$\\pm${0.5*(s_A2['sigma_lo']+s_A2['sigma_hi']):.2f}")
ax.hist(P_bs_B, bins=bins_fund, color="tab:green", alpha=0.45, density=True,
        label=f"time-domain 2-harm (fund.)  {s_B2['median']:.2f}$\\pm${0.5*(s_B2['sigma_lo']+s_B2['sigma_hi']):.2f}")
ax.hist(P_bs_A_n1, bins=bins_harm, color="tab:blue", alpha=0.55, density=True,
        label=f"LS nterms=1 (harm.)  {s_A1ls['median']:.2f}$\\pm${0.5*(s_A1ls['sigma_lo']+s_A1ls['sigma_hi']):.2f}")
ax.hist(P_bs_A1, bins=bins_harm, color="tab:cyan", alpha=0.45, density=True,
        label=f"time-domain single-sine (harm.)  {s_A1['median']:.2f}$\\pm${0.5*(s_A1['sigma_lo']+s_A1['sigma_hi']):.2f}")
ax.axvline(s_A2["median"], color="tab:red", lw=1)
ax.axvline(s_B2["median"], color="tab:green", lw=1, ls="--")
ax.axvline(s_A1ls["median"], color="tab:blue", lw=1)
ax.axvline(s_A1["median"], color="tab:cyan", lw=1, ls="--")
ax.axvspan(s_B2["ci95_lo"], s_B2["ci95_hi"], color="tab:green", alpha=0.10)
ax.set_xlabel("Bootstrap period [min]")
ax.set_ylabel("density")
ax.set_title(f"(iii) Wild-bootstrap period distributions ({NBOOT} replicates, times fixed)\n"
             "frequency-domain (LS) and time-domain bootstraps coincide for both fundamental and harmonic")
ax.legend(fontsize=8, loc="upper center")

fig_path = OUT / "agent2_freq_vs_time.png"
fig.savefig(fig_path, dpi=150)
print(f"figure -> {fig_path}")

# ---------------------------------------------------------------- final summary
print()
print("=" * 72)
print("SUMMARY")
print("=" * 72)
print(f"  (A) LS nterms=1       : {ls_results[1]['period']:.3f}  +{s_A1ls['sigma_hi']:.3f}/-{s_A1ls['sigma_lo']:.3f} min  (harmonic; FAP {ls_results[1]['fap']:.2g})")
print(f"  (B) TD single-sine    : {p1_best:.3f}  +{s_A1['sigma_hi']:.3f}/-{s_A1['sigma_lo']:.3f} min  (harmonic)  <-- equals (A) nterms=1")
print(f"  (A) LS nterms=2       : {p2_best:.3f}  +{s_A2['sigma_hi']:.3f}/-{s_A2['sigma_lo']:.3f} min  (fundamental)")
print(f"  (B) TD 2-harmonic     : {p2td_best:.3f}  +{s_B2['sigma_hi']:.3f}/-{s_B2['sigma_lo']:.3f} min  (fundamental)  <-- equals (A) nterms=2")
print(f"  (A) LS nterms=3       : {ls_results[3]['period']:.3f} min  (fundamental check)")
print(f"  frequency<->time agreement: {max(max_abs_1, max_abs_2):.1e} (max abs power diff)")
print(f"  BEST PERIOD ESTIMATE  : {0.5*(p2_best+p2td_best):.2f} min fundamental "
      f"(harmonic at {0.5*(ls_results[1]['period']+p1_best):.2f} min)")
