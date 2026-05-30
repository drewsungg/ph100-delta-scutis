"""Chi-squared model comparison for the AM CVn light curve, RECALIBRATED ERRORS.

This rebuilds the chi-squared / BIC / AIC / F-test model-comparison analysis using
the time-resolved RECALIBRATED per-point errors (`diff_flux_err_recal`) instead of
the original, too-small formal photometric errors (`diff_flux_err`).

Why this matters
----------------
With the original formal errors (photon noise only) the reduced chi^2 of even the
best model was ~2.5, so absolute chi^2 p-values and goodness-of-fit statements were
NOT trustworthy (only the relative ordering of models was meaningful). With the
recalibrated errors -- which add a time-growing systematic floor tracking the
degradation of the data -- the best model's reduced chi^2 should sit near 1, so the
p-values, BIC, AIC and F-tests become absolutely interpretable.

For each model we report: weighted chi^2, dof, reduced chi^2, BIC, AIC, the chi^2
goodness-of-fit p-value, and rms of residuals. We do this for BOTH error sets so the
OLD vs NEW comparison is apples-to-apples and reproducible from one script.

Models
------
  1. constant
  2. single sine, period fixed at 8.77 min  (the LS single-term peak = 1st harmonic)
  3. single sine, period fixed at 17.5 min
  4. single sine, period free (fit it)
  5. two-harmonic Fourier model, fundamental ~17.59 min, period free
  6. three-harmonic Fourier model, fundamental ~17.59 min, period free

lmfit is used for the period-free, non-linear fits (4,5,6): it performs weighted
Levenberg-Marquardt least squares with the per-point errors as weights and reports
chi^2, redchi, bic, aic and parameter uncertainties (incl. the period) directly.
The fixed-period / linear models (1,2,3) are done by weighted linear least squares
and scored identically so the two paths are consistent.

Outputs
-------
  analysis/project/periodograms/AM_CVn_sequence_X42421BZ/chi2_recal_summary.csv
"""
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats
from lmfit import Model, Parameters

ROOT = Path(__file__).resolve().parents[1]
LC = ROOT / "analysis/project/photometry/AM_CVn_sequence_X42421BZ/differential_light_curve_recal.csv"
OUT = ROOT / "analysis/project/periodograms/AM_CVn_sequence_X42421BZ/chi2_recal_summary.csv"

P_HARM = 8.77      # LS single-term peak (1st harmonic of the fundamental)
P_LIT = 17.5       # literature / "double the harmonic" single sine
P_FUND = 17.59     # adopted fundamental for the Fourier models (period left free)

# ----------------------------------------------------------------------------- data
df = pd.read_csv(LC)
good = df[df.good.astype(bool) & np.isfinite(df.diff_flux_norm)].sort_values("jd").copy()

t = (good.jd.to_numpy(float) - good.jd.min()) * 24 * 60          # minutes
y = good.diff_flux_norm.to_numpy(float)
# scale raw-flux errors into normalized-flux units exactly as the pipeline scaled flux
scale = (good.diff_flux_norm / good.diff_flux).to_numpy(float)
dy_old = good.diff_flux_err.to_numpy(float) * scale              # original formal error
dy_new = good.diff_flux_err_recal.to_numpy(float) * scale        # recalibrated error

N = len(y)
print(f"N = {N}")
print(f"light-curve rms                  : {100*np.std(y):.3f} %")
print(f"median formal error  (OLD)       : {100*np.median(dy_old):.3f} %")
print(f"median recalibrated error (NEW)  : {100*np.median(dy_new):.3f} %  "
      f"(range {100*dy_new.min():.3f}-{100*dy_new.max():.3f} %)")
print()


# --------------------------------------------------------------- scoring utilities
def score(resid, dy, k):
    """Score a fit given residuals, per-point errors, and number of free params k.

    Returns chi^2, dof, reduced chi^2, BIC, AIC, chi^2 p-value, rms (in %).
    BIC/AIC use the Gaussian likelihood including the data-dependent
    sum(log(2*pi*sigma^2)) term so they are absolutely comparable across error sets;
    differences within one error set match lmfit's bic/aic exactly.
    """
    chi2 = float(np.sum((resid / dy) ** 2))
    dof = N - k
    red = chi2 / dof
    p = float(stats.chi2.sf(chi2, dof))
    rms = 100 * float(np.sqrt(np.mean(resid ** 2)))
    # log-likelihood for Gaussian errors: -0.5*(chi2 + sum log(2 pi sigma^2))
    const = float(np.sum(np.log(2 * np.pi * dy ** 2)))
    neg2logL = chi2 + const
    bic = neg2logL + k * np.log(N)
    aic = neg2logL + 2 * k
    return dict(chi2=chi2, dof=dof, redchi=red, bic=bic, aic=aic, pvalue=p, rms=rms, k=k)


def wls_fourier(period, n_harm, dy):
    """Weighted least-squares Fourier fit at FIXED period. Returns model, k."""
    cols = [np.ones_like(t)]
    for h in range(1, n_harm + 1):
        ph = 2 * np.pi * h * t / period
        cols += [np.sin(ph), np.cos(ph)]
    A = np.column_stack(cols)
    w = 1.0 / dy
    coef, *_ = np.linalg.lstsq(A * w[:, None], y * w, rcond=None)
    return A @ coef, A.shape[1]


def wls_const(dy):
    c = np.average(y, weights=1.0 / dy ** 2)
    return np.full_like(y, c), 1


# ------------------------------------------------------------------- lmfit models
def sine_model(t, c, amp, period, phase):
    return c + amp * np.sin(2 * np.pi * t / period + phase)


def two_harm_model(t, c, a1, b1, a2, b2, period):
    w = 2 * np.pi / period
    return (c + a1 * np.sin(w * t) + b1 * np.cos(w * t)
              + a2 * np.sin(2 * w * t) + b2 * np.cos(2 * w * t))


def three_harm_model(t, c, a1, b1, a2, b2, a3, b3, period):
    w = 2 * np.pi / period
    return (c + a1 * np.sin(w * t) + b1 * np.cos(w * t)
              + a2 * np.sin(2 * w * t) + b2 * np.cos(2 * w * t)
              + a3 * np.sin(3 * w * t) + b3 * np.cos(3 * w * t))


def lmfit_period_free(model, params, dy):
    """Run an lmfit weighted fit; return (result, model_array, k)."""
    res = model.fit(y, params, t=t, weights=1.0 / dy, method="leastsq")
    return res, res.best_fit, res.nvarys


# ============================================================ run for an error set
def run_all(dy, tag):
    rows = {}

    # 1. constant
    m, k = wls_const(dy)
    rows["constant"] = score(y - m, dy, k)

    # 2. sine fixed @ 8.77 (linear: c + a sin + b cos at fixed P -> 3 params)
    m, k = wls_fourier(P_HARM, 1, dy)
    rows["sine@8.77 (fixed)"] = score(y - m, dy, k)

    # 3. sine fixed @ 17.5
    m, k = wls_fourier(P_LIT, 1, dy)
    rows["sine@17.5 (fixed)"] = score(y - m, dy, k)

    # 4. single sine, period free (lmfit)
    smod = Model(sine_model)
    p = Parameters()
    p.add("c", value=np.median(y))
    p.add("amp", value=0.01, min=0)
    p.add("period", value=P_FUND, min=10, max=40)
    p.add("phase", value=0)
    res4, m4, k4 = lmfit_period_free(smod, p, dy)
    s = score(y - m4, dy, k4)
    s["period"] = res4.params["period"].value
    s["period_err"] = res4.params["period"].stderr
    rows["sine free-P"] = s

    # 5. two-harmonic, fundamental free (lmfit)
    h2 = Model(two_harm_model)
    p = Parameters()
    p.add("c", value=np.median(y))
    for h in (1, 2):
        p.add(f"a{h}", value=0.005)
        p.add(f"b{h}", value=0.005)
    p.add("period", value=P_FUND, min=10, max=40)
    res5, m5, k5 = lmfit_period_free(h2, p, dy)
    s = score(y - m5, dy, k5)
    s["period"] = res5.params["period"].value
    s["period_err"] = res5.params["period"].stderr
    rows["2-harm free-P"] = s
    res5_keep = res5

    # 6. three-harmonic, fundamental free (lmfit)
    h3 = Model(three_harm_model)
    p = Parameters()
    p.add("c", value=np.median(y))
    for h in (1, 2, 3):
        p.add(f"a{h}", value=0.005)
        p.add(f"b{h}", value=0.005)
    p.add("period", value=P_FUND, min=10, max=40)
    res6, m6, k6 = lmfit_period_free(h3, p, dy)
    s = score(y - m6, dy, k6)
    s["period"] = res6.params["period"].value
    s["period_err"] = res6.params["period"].stderr
    rows["3-harm free-P"] = s

    # print
    print(f"=== {tag} ===")
    hdr = f"{'model':20s} {'chi2':>9s} {'dof':>4s} {'redchi':>7s} {'BIC':>9s} {'AIC':>9s} {'p':>10s} {'rms%':>6s}"
    print(hdr)
    for nm, s in rows.items():
        print(f"{nm:20s} {s['chi2']:9.2f} {s['dof']:4d} {s['redchi']:7.3f} "
              f"{s['bic']:9.2f} {s['aic']:9.2f} {s['pvalue']:10.3g} {s['rms']:6.3f}")
    print()
    return rows, res5_keep


rows_old, _ = run_all(dy_old, "OLD formal errors (diff_flux_err)")
rows_new, res5_new = run_all(dy_new, "NEW recalibrated errors (diff_flux_err_recal)")


# ---------------------------------------------------- amplitudes from 2-harm (NEW)
a1, b1 = res5_new.params["a1"].value, res5_new.params["b1"].value
a2, b2 = res5_new.params["a2"].value, res5_new.params["b2"].value
amp1, amp2 = np.hypot(a1, b1), np.hypot(a2, b2)
P5 = res5_new.params["period"].value
P5e = res5_new.params["period"].stderr
print("--- 2-harmonic fit (NEW errors) parameters ---")
print(f"  fundamental period  = {P5:.3f} +/- {P5e:.3f} min")
print(f"  1st-harmonic amp    = {100*amp1:.3f} %")
print(f"  2nd-harmonic amp    = {100*amp2:.3f} %  "
      f"({'stronger' if amp2 > amp1 else 'weaker'} than fundamental "
      f"-> single-sine LS locks onto P/2 = {P5/2:.2f} min)")
print()


# ------------------------------------------------ nested model comparisons (F + dBIC)
def ftest(chi2_s, k_s, chi2_c, k_c):
    dnum, dden = k_c - k_s, N - k_c
    F = ((chi2_s - chi2_c) / dnum) / (chi2_c / dden)
    p = float(stats.f.sf(F, dnum, dden))
    sig = stats.norm.isf(max(p, 1e-300))
    return F, p, sig


def compare(rows, tag):
    print(f"=== nested comparisons :: {tag} ===")
    pairs = [
        ("constant -> sine@8.77", "constant", "sine@8.77 (fixed)"),
        ("constant -> 2-harm",    "constant", "2-harm free-P"),
        ("sine@8.77 -> 2-harm",   "sine@8.77 (fixed)", "2-harm free-P"),
    ]
    out = []
    for nm, s_key, c_key in pairs:
        s, c = rows[s_key], rows[c_key]
        F, p, sig = ftest(s["chi2"], s["k"], c["chi2"], c["k"])
        dbic = c["bic"] - s["bic"]   # negative -> complex model favored
        print(f"  {nm:24s}  dBIC={dbic:+8.2f}   F={F:6.2f}  p={p:10.3g}  (~{sig:4.1f} sigma)")
        out.append(dict(comparison=nm, error_set=tag, delta_bic=dbic, F=F, p_value=p, sigma=sig))
    print()
    return out


cmp_old = compare(rows_old, "OLD")
cmp_new = compare(rows_new, "NEW")


# ----------------------------------------------------------------------- write CSV
records = []
for tag, rows in [("OLD_formal", rows_old), ("NEW_recal", rows_new)]:
    for nm, s in rows.items():
        records.append(dict(
            error_set=tag, model=nm,
            chi2=round(s["chi2"], 3), dof=s["dof"], k=s["k"],
            redchi=round(s["redchi"], 4),
            bic=round(s["bic"], 3), aic=round(s["aic"], 3),
            chi2_pvalue=s["pvalue"], rms_pct=round(s["rms"], 4),
            period_min=round(s["period"], 4) if "period" in s and s["period"] is not None else "",
            period_err_min=round(s["period_err"], 4) if s.get("period_err") is not None else "",
        ))
summary = pd.DataFrame(records)

# append the nested-comparison block as extra rows for completeness
cmp_records = []
for c in cmp_old + cmp_new:
    cmp_records.append(dict(
        error_set="OLD_formal" if c["error_set"] == "OLD" else "NEW_recal",
        model=f"CMP: {c['comparison']}",
        chi2="", dof="", k="", redchi="",
        bic="", aic="", chi2_pvalue=c["p_value"], rms_pct="",
        period_min="", period_err_min="",
        delta_bic=round(c["delta_bic"], 3), F=round(c["F"], 4), sigma=round(c["sigma"], 3),
    ))
summary = pd.concat([summary, pd.DataFrame(cmp_records)], ignore_index=True)

OUT.parent.mkdir(parents=True, exist_ok=True)
summary.to_csv(OUT, index=False)
print(f"wrote {OUT}")
