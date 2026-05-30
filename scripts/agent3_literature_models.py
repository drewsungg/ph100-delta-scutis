"""Agent-3 literature-model cross-check for AM CVn.

Purpose
-------
The project found a ~17.59 min photometric period (with a strong first harmonic
near 8.77 min) in one night of V-band photometry of AM CVn.  This script tests
the literature-motivated claims about the system against OUR data:

  * Is our ~17.6 min signal consistent with the cataloged orbital period
    (1028.73 s = 17.146 min) or the superhump (1051.2 s = 17.520 min)?
  * Are there any short-period signals in our data near the project-lead's
    candidate periods of 115-120 s and 26.3 s?
  * What can our 48.5 s cadence actually detect?  We push the Lomb-Scargle
    periodogram well past the pseudo-Nyquist frequency and document the
    aliasing situation honestly.

Uses astropy.timeseries.LombScargle (VanderPlas 2018), the community standard.

Outputs (under analysis/project/periodograms/AM_CVn_sequence_X42421BZ/):
  * agent3_highfreq_periodogram.png  -- full periodogram + window + zoom panels
  * agent3_highfreq_periodogram.csv  -- the high-frequency periodogram
  * agent3_period_assessment.csv     -- power/FAP at all named candidate periods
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
LC = ROOT / "analysis/project/photometry/AM_CVn_sequence_X42421BZ/differential_light_curve_recal.csv"
OUT = ROOT / "analysis/project/periodograms/AM_CVn_sequence_X42421BZ"
OUT.mkdir(parents=True, exist_ok=True)

SEC = 1.0 / 60.0  # one second expressed in minutes

# Cataloged / claimed periods (in minutes) with labels
CATALOG = {
    "orbital 1028.73 s (Nelemans+2001/Skillman+1999)": 1028.73 * SEC,
    "superhump 1051.2 s (Skillman+1999)":              1051.2 * SEC,
    "neg.superhump 1011 s (Solheim/Nelemans)":         1011.0 * SEC,
    "superhump 1st harmonic 525.6 s":                  525.6 * SEC,
    "claim: 115-120 s photometric (mid 117.5 s)":      117.5 * SEC,
    "claim: 26.3 s":                                   26.3 * SEC,
    "Solheim 262.8 s (possible '26.3' typo x10)":      262.8 * SEC,
    "our detection ~17.59 min":                        17.59,
    "our 1st harmonic ~8.77 min":                      8.77,
}


def robust_sigma(x):
    med = np.nanmedian(x)
    return 1.4826 * np.nanmedian(np.abs(x - med))


# ---------------------------------------------------------------- load data
df = pd.read_csv(LC)
good = df[df.good.astype(bool) & np.isfinite(df.diff_flux_norm)].sort_values("jd").copy()
t_min = (good.jd.to_numpy(float) - good.jd.min()) * 24 * 60   # minutes from start
y = good.diff_flux_norm.to_numpy(float)
y = y - np.median(y)
# Use the recalibrated per-point errors when available; fall back to robust sigma.
if "diff_flux_err_recal" in good:
    dy = good.diff_flux_err_recal.to_numpy(float)
    dy = np.where(np.isfinite(dy) & (dy > 0), dy, robust_sigma(y))
else:
    dy = np.full_like(y, max(robust_sigma(y), 1e-4))

N = len(y)
ts = np.sort(t_min)
dt = np.diff(ts)
baseline = t_min.max() - t_min.min()
cad_med = np.median(dt)
cad_min = dt.min()
nyq_period_med = 2 * cad_med           # pseudo-Nyquist period from median cadence
nyq_period_min = 2 * cad_min           # from the shortest gap
f_res = 1.0 / baseline                 # frequency resolution ~ 1/T

print("=" * 70)
print("DATA SUMMARY (recalibrated light curve)")
print("=" * 70)
print(f"N good points          : {N}")
print(f"baseline               : {baseline:.2f} min")
print(f"median cadence         : {cad_med*60:.1f} s")
print(f"min cadence (gap)      : {cad_min*60:.1f} s")
print(f"freq resolution 1/T    : {f_res:.4f} cyc/min")
print(f"pseudo-Nyquist (median): P = {nyq_period_med:.3f} min = {nyq_period_med*60:.1f} s")
print(f"pseudo-Nyquist (min gap): P = {nyq_period_min:.3f} min = {nyq_period_min*60:.1f} s")
print(f"light-curve rms        : {100*np.std(y):.3f} %")
print(f"median per-point error : {100*np.median(dy):.3f} %")
print()

ls = LombScargle(t_min, y, dy)  # fit_mean=True default

# ---------------------------------------------------------------- HIGH-FREQUENCY periodogram
# Push to a frequency well past Nyquist so we can see (and label) aliases.
# Max frequency = 1/(20 s) so we cover the 26.3 s claim region too, even though
# it is far below Nyquist and therefore irretrievably aliased.
pmin_hi = 20.0 * SEC     # 20 s
pmax_hi = 30.0           # 30 min (well above our 17.6 min)
freq, power = ls.autopower(
    minimum_frequency=1.0 / pmax_hi,
    maximum_frequency=1.0 / pmin_hi,
    samples_per_peak=10,
)
period = 1.0 / freq

# False-alarm levels (Baluev) for reference horizontal lines
fap_levels = [0.5, 0.1, 0.01]
try:
    fap_power = ls.false_alarm_level(fap_levels)
except Exception:
    fap_power = [np.nan] * len(fap_levels)

# Save the periodogram
pg = pd.DataFrame({"freq_cyc_per_min": freq,
                   "period_min": period,
                   "period_s": period * 60.0,
                   "power": power})
pg.to_csv(OUT / "agent3_highfreq_periodogram.csv", index=False)

ipk = int(np.argmax(power))
print("=" * 70)
print("HIGH-FREQUENCY LOMB-SCARGLE (20 s -> 30 min)")
print("=" * 70)
print(f"global peak: P = {period[ipk]:.4f} min ({period[ipk]*60:.1f} s)  "
      f"power={power[ipk]:.4f}  FAP={ls.false_alarm_probability(power[ipk]):.3g}")
print(f"FAP power levels  {fap_levels} -> {np.round(fap_power,4)}")
print()

# ---------------------------------------------------------------- power at named candidates
print("=" * 70)
print("POWER & FALSE-ALARM PROBABILITY AT NAMED / CLAIMED PERIODS")
print("=" * 70)
rows = []
for label, P in CATALOG.items():
    f = 1.0 / P
    above_nyq = P < nyq_period_med  # below pseudo-Nyquist period == above Nyquist freq
    pw = float(ls.power(f))
    fap = float(ls.false_alarm_probability(pw))
    flag = "BELOW-NYQUIST (aliased)" if above_nyq else "resolvable"
    rows.append({"label": label, "period_min": P, "period_s": P * 60.0,
                 "freq_cyc_per_min": f, "power": pw, "FAP": fap,
                 "sampling": flag})
    print(f"  {label:52s}  P={P*60:8.2f}s  power={pw:.4f}  FAP={fap:.3g}  [{flag}]")
print()
pd.DataFrame(rows).to_csv(OUT / "agent3_period_assessment.csv", index=False)

# ---------------------------------------------------------------- targeted scan: 100-130 s band
# Does ANY power sit near the claimed 115-120 s signal?  Search a band 90-140 s.
band_lo, band_hi = 90.0 * SEC, 140.0 * SEC
m = (period >= band_lo) & (period <= band_hi)
if m.any():
    jb = np.argmax(power[m])
    Pb = period[m][jb]
    pwb = power[m][jb]
    print("=" * 70)
    print("TARGETED 90-140 s BAND (the claimed 115-120 s signal)")
    print("=" * 70)
    print(f"  Best peak in band: P = {Pb*60:.2f} s  power = {pwb:.4f}  "
          f"FAP = {ls.false_alarm_probability(pwb):.3g}")
    print(f"  Band-max power vs global-peak power: {pwb/power[ipk]:.3f}")
    print(f"  (Note: pseudo-Nyquist period is {nyq_period_med*60:.1f} s; "
          f"115-120 s is {'ABOVE' if 117.5*SEC > nyq_period_med else 'BELOW'} it.)")
    print()

# ---------------------------------------------------------------- spectral window (aliasing)
win = LombScargle(t_min, np.ones_like(y), fit_mean=False, center_data=False)
wf_freq, wf_power = win.autopower(minimum_frequency=1.0 / pmax_hi,
                                  maximum_frequency=1.0 / pmin_hi,
                                  samples_per_peak=10)
wf_period = 1.0 / wf_freq

# ---------------------------------------------------------------- figure
fig, ax = plt.subplots(3, 1, figsize=(11, 11))

# Panel 1: full periodogram in frequency, mark Nyquist and candidates
ax[0].plot(freq, power, lw=0.7, color="navy")
for lev, pw in zip(fap_levels, fap_power):
    if np.isfinite(pw):
        ax[0].axhline(pw, ls=":", color="gray", lw=0.8)
        ax[0].text(freq.max(), pw, f" FAP {lev}", va="bottom", ha="right",
                   fontsize=7, color="gray")
f_nyq = 1.0 / nyq_period_med
ax[0].axvline(f_nyq, color="red", ls="--", lw=1.2,
              label=f"pseudo-Nyquist ({nyq_period_med*60:.0f} s)")
# candidate frequencies
for label, P, col in [("17.59 min", 17.59, "green"),
                      ("8.77 min", 8.77, "darkorange"),
                      ("1028.7 s orb", 1028.73 * SEC, "purple"),
                      ("1051.2 s SH", 1051.2 * SEC, "magenta"),
                      ("117.5 s claim", 117.5 * SEC, "brown"),
                      ("26.3 s claim", 26.3 * SEC, "black")]:
    ax[0].axvline(1.0 / P, color=col, lw=0.8, alpha=0.6)
ax[0].set_xlabel("frequency (cycles / min)")
ax[0].set_ylabel("LS power")
ax[0].set_title("AM CVn high-frequency Lomb-Scargle (recal LC); "
                "frequencies right of red dashed line are aliased")
ax[0].legend(loc="upper right", fontsize=8)

# Panel 2: zoom on the 90-140 s band (the 115-120 s claim)
m2 = (period >= 60 * SEC) & (period <= 200 * SEC)
ax[1].plot(period[m2] * 60, power[m2], lw=0.9, color="navy")
ax[1].axvspan(115, 120, color="brown", alpha=0.2, label="claimed 115-120 s")
ax[1].axvline(nyq_period_med * 60, color="red", ls="--",
              label=f"pseudo-Nyquist {nyq_period_med*60:.0f} s")
for lev, pw in zip(fap_levels, fap_power):
    if np.isfinite(pw):
        ax[1].axhline(pw, ls=":", color="gray", lw=0.8)
ax[1].set_xlabel("period (s)")
ax[1].set_ylabel("LS power")
ax[1].set_title("Zoom: 60-200 s band -- is there power near 115-120 s?")
ax[1].legend(loc="upper right", fontsize=8)

# Panel 3: spectral window function
ax[2].plot(wf_freq, wf_power, lw=0.7, color="darkred")
ax[2].axvline(f_nyq, color="red", ls="--", lw=1.0)
ax[2].set_xlabel("frequency (cycles / min)")
ax[2].set_ylabel("window power")
ax[2].set_title("Spectral window function (sampling pattern) -- "
                "alias spacing ~ 1/cadence")

fig.tight_layout()
fig.savefig(OUT / "agent3_highfreq_periodogram.png", dpi=130)
print(f"Saved figure  -> {OUT / 'agent3_highfreq_periodogram.png'}")
print(f"Saved CSV     -> {OUT / 'agent3_highfreq_periodogram.csv'}")
print(f"Saved CSV     -> {OUT / 'agent3_period_assessment.csv'}")

# ---------------------------------------------------------------- orbital vs superhump test
print()
print("=" * 70)
print("ORBITAL (1028.73 s) vs SUPERHUMP (1051.2 s) -- can we distinguish?")
print("=" * 70)
P_orb = 1028.73 * SEC
P_sh = 1051.2 * SEC
df_sep = abs(1.0 / P_orb - 1.0 / P_sh)            # frequency separation
print(f"  orbital  = {P_orb:.4f} min ({P_orb*60:.2f} s),  f = {1/P_orb:.5f} cyc/min")
print(f"  superhump= {P_sh:.4f} min ({P_sh*60:.2f} s),  f = {1/P_sh:.5f} cyc/min")
print(f"  |df| between them   : {df_sep:.5f} cyc/min")
print(f"  our freq resolution : {f_res:.5f} cyc/min  (= 1/baseline)")
print(f"  resolution ratio    : need |df| > 1/T to separate -> "
      f"{'RESOLVABLE' if df_sep > f_res else 'UNRESOLVED (single blended peak)'}")
print(f"  beat period orb<->SH: {1.0/df_sep/60:.2f} h  "
      f"(this is the ~13.4 h disk-precession period)")
