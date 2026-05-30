"""Chi-squared model comparison for the AM CVn light curve using lmfit.

lmfit performs weighted non-linear least squares (Levenberg-Marquardt) with the
actual per-point photometric errors as weights, and reports chi-square, reduced
chi-square, BIC and AIC directly. The fundamental period is a FREE parameter, so
the fit returns a period with an uncertainty.
"""
import numpy as np
import pandas as pd
from pathlib import Path
from lmfit import Model, Parameters

ROOT = Path(__file__).resolve().parents[1]
LC = ROOT / "analysis/project/photometry/AM_CVn_sequence_X42421BZ/differential_light_curve.csv"

df = pd.read_csv(LC)
good = df[df.good.astype(bool) & np.isfinite(df.diff_flux_norm)].sort_values("jd").copy()

t = (good.jd.to_numpy(float) - good.jd.min()) * 24 * 60          # minutes
y = good.diff_flux_norm.to_numpy(float)
scale = (good.diff_flux_norm / good.diff_flux).to_numpy(float)
dy = good.diff_flux_err.to_numpy(float) * scale                  # error on normalized flux
weights = 1.0 / dy                                               # lmfit weights residual by this

N = len(y)
print(f"N = {N}   rms = {100*np.std(y):.3f}%   median formal err = {100*np.median(dy):.3f}%\n")


# ---------------- model definitions ----------------
def const_model(t, c):
    return c * np.ones_like(t)

def sine_model(t, c, amp, period, phase):
    return c + amp * np.sin(2 * np.pi * t / period + phase)

def two_harm_model(t, c, a1, b1, a2, b2, period):
    w = 2 * np.pi / period
    return (c + a1*np.sin(w*t) + b1*np.cos(w*t)
              + a2*np.sin(2*w*t) + b2*np.cos(2*w*t))


def fit_and_report(name, model, params):
    res = model.fit(y, params, t=t, weights=weights, method="leastsq")
    print(f"--- {name} ---")
    print(f"  chi-square      = {res.chisqr:8.2f}")
    print(f"  reduced chi-sq  = {res.redchi:8.3f}   (dof = {res.nfree})")
    print(f"  BIC             = {res.bic:8.2f}")
    print(f"  AIC             = {res.aic:8.2f}")
    if "period" in res.params and res.params["period"].vary:
        p = res.params["period"]
        err = p.stderr if p.stderr is not None else float("nan")
        print(f"  fitted period   = {p.value:.3f} +/- {err:.3f} min")
    print()
    return res


# constant
cmod = Model(const_model)
p = Parameters(); p.add("c", value=np.median(y))
r_const = fit_and_report("constant", cmod, p)

# single sine, period free, started near the LS harmonic peak (8.77)
smod = Model(sine_model)
p = Parameters()
p.add("c", value=np.median(y)); p.add("amp", value=0.01, min=0)
p.add("period", value=8.77, min=2, max=120); p.add("phase", value=0)
r_sine8 = fit_and_report("single sine (start 8.77 min)", smod, p)

# single sine, period free, started near the fundamental (17.5)
p = Parameters()
p.add("c", value=np.median(y)); p.add("amp", value=0.01, min=0)
p.add("period", value=17.5, min=10, max=40); p.add("phase", value=0)
r_sine17 = fit_and_report("single sine (start 17.5 min)", smod, p)

# two-harmonic, fundamental period free, started near 17.6
hmod = Model(two_harm_model)
p = Parameters()
p.add("c", value=np.median(y))
p.add("a1", value=0.005); p.add("b1", value=0.005)
p.add("a2", value=0.005); p.add("b2", value=0.005)
p.add("period", value=17.6, min=10, max=40)
r_2h = fit_and_report("two-harmonic (fundamental free)", hmod, p)

# amplitude of fundamental & harmonic from the 2-harmonic fit
a1, b1 = r_2h.params["a1"].value, r_2h.params["b1"].value
a2, b2 = r_2h.params["a2"].value, r_2h.params["b2"].value
print(f"  fundamental amplitude (1st harm) = {100*np.hypot(a1,b1):.3f}%")
print(f"  2nd-harmonic amplitude           = {100*np.hypot(a2,b2):.3f}%")
print(f"  -> 2nd harmonic is {'stronger' if np.hypot(a2,b2)>np.hypot(a1,b1) else 'weaker'} "
      f"than the fundamental, which is why single-sinusoid LS reports P/2.\n")

print("================ summary (lower BIC = better model) ================")
print(f"{'model':32s} {'chi2':>9s} {'redchi':>8s} {'BIC':>9s}")
for nm, r in [("constant", r_const),
              ("sine ~8.77 min", r_sine8),
              ("sine ~17.5 min", r_sine17),
              ("2-harmonic ~17.6 min", r_2h)]:
    print(f"{nm:32s} {r.chisqr:9.1f} {r.redchi:8.3f} {r.bic:9.1f}")
