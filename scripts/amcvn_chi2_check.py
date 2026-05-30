"""Chi-squared goodness-of-fit and model comparison for the AM CVn light curve.

Uses the actual per-point photometric uncertainties (diff_flux_err) from the
pipeline output, so chi-squared is physically meaningful:
  - Is the data/error model self-consistent? (reduced chi^2 of constant model)
  - Which period model actually fits? (chi^2, reduced chi^2, p-value, F-test)
"""
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
LC = ROOT / "analysis/project/photometry/AM_CVn_sequence_X42421BZ/differential_light_curve.csv"

df = pd.read_csv(LC)
good = df[df.good.astype(bool) & np.isfinite(df.diff_flux_norm)].sort_values("jd").copy()

t = (good.jd.to_numpy(float) - good.jd.min()) * 24 * 60   # minutes
y = good.diff_flux_norm.to_numpy(float)
# per-point error on the NORMALIZED flux: scale the raw diff_flux_err the same
# way diff_flux_norm was scaled from diff_flux.
scale = (good.diff_flux_norm / good.diff_flux).to_numpy(float)
dy = (good.diff_flux_err.to_numpy(float)) * scale

N = len(y)
print(f"N = {N}")
print(f"light-curve rms                 : {100*np.std(y):.3f} %")
print(f"median formal error (diff_flux) : {100*np.median(dy):.3f} %")
print()


def chi2_report(name, model, k):
    """k = number of fitted parameters."""
    resid = y - model
    chi2 = np.sum((resid / dy) ** 2)
    dof = N - k
    red = chi2 / dof
    # p-value: prob of chi2 this large or larger if model is correct
    p = stats.chi2.sf(chi2, dof)
    rms = 100 * np.sqrt(np.mean(resid ** 2))
    print(f"{name:28s}  chi2={chi2:8.1f}  dof={dof:4d}  "
          f"chi2_red={red:6.3f}  p={p:9.3g}  rms={rms:5.3f}%")
    return chi2, dof, red


def fit_fourier(period, n_harm):
    cols = [np.ones_like(t)]
    for h in range(1, n_harm + 1):
        ph = 2 * np.pi * h * t / period
        cols += [np.sin(ph), np.cos(ph)]
    A = np.column_stack(cols)
    w = 1.0 / dy
    coef, *_ = np.linalg.lstsq(A * w[:, None], y * w, rcond=None)
    return A @ coef, A.shape[1]


print("=== Chi-squared goodness of fit (using formal photometric errors) ===")
m_const = np.full_like(y, np.average(y, weights=1/dy**2))
c0, d0, r0 = chi2_report("constant", m_const, 1)

m1, k1 = fit_fourier(8.766, 1)
c1, d1, r1 = chi2_report("sine @ 8.77 min (1 harm)", m1, k1)

m2, k2 = fit_fourier(17.62, 2)
c2, d2, r2 = chi2_report("2-harmonic @ 17.62 min", m2, k2)

m17, k17 = fit_fourier(17.5, 1)
c17, d17, r17 = chi2_report("sine @ 17.5 min (1 harm)", m17, k17)

m3, k3 = fit_fourier(17.62, 3)
c3, d3, r3 = chi2_report("3-harmonic @ 17.62 min", m3, k3)
print()

print("=== F-test: does adding the model improve the fit significantly? ===")
def ftest(chi2_simple, k_simple, chi2_complex, k_complex):
    dnum = k_complex - k_simple
    dden = N - k_complex
    F = ((chi2_simple - chi2_complex) / dnum) / (chi2_complex / dden)
    p = stats.f.sf(F, dnum, dden)
    return F, p

for name, c_s, k_s, c_c, k_c in [
    ("constant -> sine@8.77",      c0, 1, c1, k1),
    ("constant -> 2-harm@17.62",   c0, 1, c2, k2),
    ("sine@8.77 -> 2-harm@17.62",  c1, k1, c2, k2),
]:
    F, p = ftest(c_s, k_s, c_c, k_c)
    print(f"  {name:30s}  F={F:6.2f}  p={p:9.3g}")
print()

print("Note: reduced chi^2 > 1 for ALL models because the real scatter")
print(f"({100*np.std(y):.2f}%) exceeds the formal errors ({100*np.median(dy):.2f}%)")
print("-> there is excess (red/systematic) noise beyond photon statistics.")
print("The comparison BETWEEN models is still valid; the period that lowers")
print("chi^2 the most is the better description of the data.")
