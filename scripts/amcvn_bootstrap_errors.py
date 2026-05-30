"""Recompute AM CVn uncertainties empirically (no flat error inflation).

Two principled steps:

1. ADDITIVE systematic floor (jitter), not a multiplicative scaling:
       sigma_i^2 = sigma_formal_i^2 + sigma_sys^2
   Solve sigma_sys so the best model gives reduced chi^2 = 1. This keeps the
   relative weighting of points (bright vs faint) but adds the systematic term
   the formal photon errors miss. More defensible than multiplying every bar by
   the same number.

2. WILD BOOTSTRAP for parameter uncertainties (period, amplitudes):
   Refit the 2-harmonic model to y* = model + residual_i * eta_i, eta in {-1,+1},
   at the ORIGINAL observation times. The Rademacher sign-flip preserves each
   point's own residual magnitude, so the time-growing (heteroscedastic) noise
   is retained -- unlike resampling residuals from a common pool. Makes NO
   Gaussian / uniform-error assumption. The spread of the refits IS the error.
"""
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.optimize import brentq, minimize_scalar
from scipy import stats

rng = np.random.default_rng(12345)

ROOT = Path(__file__).resolve().parents[1]
LC = ROOT / "analysis/project/photometry/AM_CVn_sequence_X42421BZ/differential_light_curve.csv"
df = pd.read_csv(LC)
good = df[df.good.astype(bool) & np.isfinite(df.diff_flux_norm)].sort_values("jd").copy()
t = (good.jd.to_numpy(float) - good.jd.min()) * 24 * 60
y = good.diff_flux_norm.to_numpy(float); y = y - np.median(y)
scale = (good.diff_flux_norm / good.diff_flux).to_numpy(float)
dy0 = good.diff_flux_err.to_numpy(float) * scale          # formal (photon) errors
N = len(y)


def linfit(period, weights):
    """Weighted linear LSQ of a 2-harmonic model at fixed period. Returns (model, k)."""
    w = 2 * np.pi / period
    A = np.column_stack([np.ones_like(t),
                         np.sin(w*t), np.cos(w*t),
                         np.sin(2*w*t), np.cos(2*w*t)])
    W = weights
    coef, *_ = np.linalg.lstsq(A * W[:, None], y * W, rcond=None)
    return A @ coef, coef, A.shape[1]


def best_period(weights, p0=17.59, lo=13.0, hi=24.0):
    """Profile the period: minimize weighted SSE over the fundamental band."""
    def nsse(P):
        w = 2*np.pi/P
        A = np.column_stack([np.ones_like(t), np.sin(w*t), np.cos(w*t),
                             np.sin(2*w*t), np.cos(2*w*t)])
        coef, *_ = np.linalg.lstsq(A*weights[:,None], y*weights, rcond=None)
        r = (y - A@coef)*weights
        return float(r@r)
    res = minimize_scalar(nsse, bounds=(lo, hi), method="bounded")
    return res.x


# ---------- step 1: additive systematic floor ----------
w0 = 1.0/dy0
model0, coef0, k = linfit(best_period(w0), w0)
resid0 = y - model0

def redchi_for_sys(s):
    sig2 = dy0**2 + s**2
    return np.sum(resid0**2 / sig2) / (N - k)

# solve reduced chi^2 = 1 for sigma_sys
f = lambda s: redchi_for_sys(s) - 1.0
sigma_sys = brentq(f, 0.0, 0.1)
dy_new = np.sqrt(dy0**2 + sigma_sys**2)

print("=== Step 1: additive systematic floor ===")
print(f"formal photon error (median)   : {100*np.median(dy0):.3f} %")
print(f"fitted systematic floor sigma_sys = {100*sigma_sys:.3f} %  (added in quadrature)")
print(f"new error bar (median)          : {100*np.median(dy_new):.3f} %")
print(f"reduced chi^2 with new errors    : {np.sum(resid0**2/dy_new**2)/(N-k):.3f}  (=1 by construction)")
# compare to the crude flat inflation
print(f"(crude flat inflation would have been x{np.sqrt(np.sum(resid0**2/dy0**2)/(N-k)):.2f} on every bar)\n")

# Are the new errors well-calibrated across time? check both halves
mid = np.median(t); m1 = t < mid
for lbl, msk in [("first half", m1), ("second half", ~m1)]:
    rc = np.sum((resid0[msk]/dy_new[msk])**2)/max(msk.sum()-0,1)
    print(f"  mean (resid/newerr)^2 over {lbl:11s}: {rc:.3f}")
print()

# ---------- step 2: wild bootstrap ----------
print("=== Step 2: wild bootstrap (4000 resamples, sign-flip residuals) ===")
nboot = 4000
P_bs, A1_bs, A2_bs = np.empty(nboot), np.empty(nboot), np.empty(nboot)
escaped = 0
for b in range(nboot):
    eta = rng.choice([-1.0, 1.0], size=N)        # Rademacher
    yb = model0 + resid0 * eta
    # refit period by profiling, then linear coefs
    def nsse(P):
        w = 2*np.pi/P
        A = np.column_stack([np.ones_like(t), np.sin(w*t), np.cos(w*t),
                             np.sin(2*w*t), np.cos(2*w*t)])
        coef,*_ = np.linalg.lstsq(A, yb, rcond=None)
        r = yb - A@coef
        return float(r@r), coef
    # bounded scalar search
    res = minimize_scalar(lambda P: nsse(P)[0], bounds=(13.0, 24.0), method="bounded")
    Pb = res.x
    if Pb <= 13.05 or Pb >= 23.95:
        escaped += 1
    _, coefb = nsse(Pb)
    P_bs[b] = Pb
    A1_bs[b] = 100*np.hypot(coefb[1], coefb[2])
    A2_bs[b] = 100*np.hypot(coefb[3], coefb[4])

def ci(x):
    return np.percentile(x, [2.5, 16, 50, 84, 97.5])

for name, arr in [("period [min]", P_bs), ("fundamental amp [%]", A1_bs), ("2nd-harm amp [%]", A2_bs)]:
    lo95, lo68, med, hi68, hi95 = ci(arr)
    print(f"  {name:22s}: {med:.3f}  (+{hi68-med:.3f}/-{med-lo68:.3f} 1sigma)  "
          f"[{lo95:.3f}, {hi95:.3f}] 95% CI")
print(f"  std(period) = {P_bs.std():.3f} min ;  escaped band: {escaped}/{nboot}")
print(f"\n  --> empirical period = {np.median(P_bs):.2f} +/- {P_bs.std():.2f} min (wild bootstrap)")
print(f"  --> systematic-floor error model: sigma_i = sqrt(formal_i^2 + ({100*sigma_sys:.3f}%)^2)")

# write the empirically re-calibrated light curve
out = good.copy()
out["diff_flux_err_recal"] = dy_new / scale   # back to diff_flux units
op = ROOT / "analysis/project/photometry/AM_CVn_sequence_X42421BZ/differential_light_curve_recal.csv"
out.to_csv(op, index=False)
print(f"\nrecalibrated light curve -> {op}")
