"""Why is reduced chi^2 large? Diagnose: bad errors vs wrong model vs outliers."""
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
LC = ROOT / "analysis/project/photometry/AM_CVn_sequence_X42421BZ/differential_light_curve.csv"
df = pd.read_csv(LC)
good = df[df.good.astype(bool) & np.isfinite(df.diff_flux_norm)].sort_values("jd").copy()
t = (good.jd.to_numpy(float) - good.jd.min()) * 24 * 60
y = good.diff_flux_norm.to_numpy(float); y = y - np.median(y)
scale = (good.diff_flux_norm / good.diff_flux).to_numpy(float)
dy = good.diff_flux_err.to_numpy(float) * scale
N = len(y)

def fit(period, n_harm):
    cols = [np.ones_like(t)]
    for h in range(1, n_harm+1):
        ph = 2*np.pi*h*t/period; cols += [np.sin(ph), np.cos(ph)]
    A = np.column_stack(cols)
    w = 1/dy
    coef,*_ = np.linalg.lstsq(A*w[:,None], y*w, rcond=None)
    return y - A@coef, A.shape[1]

resid, k = fit(17.6, 2)                      # best model
chi2 = np.sum((resid/dy)**2); dof = N-k
redchi = chi2/dof
print(f"best model (2-harm @17.6): chi2={chi2:.1f}, dof={dof}, reduced chi2={redchi:.3f}\n")

# ---- cause 3: outliers? look at normalized residuals ----
z = resid/dy
print("=== Outlier check (normalized residuals z = resid/error) ===")
print(f"  |z|>3 : {np.sum(np.abs(z)>3)} points   |z|>5 : {np.sum(np.abs(z)>5)} points")
print(f"  if a few outliers dominated, removing |z|>4 would crash reduced chi2:")
keep = np.abs(z) <= 4
redchi_clip = np.sum((resid[keep]/dy[keep])**2)/(keep.sum()-k)
print(f"  reduced chi2 after clipping |z|>4 = {redchi_clip:.3f} "
      f"(removed {np.sum(~keep)} pts)  -> {'OUTLIERS' if redchi_clip<1.3 else 'NOT just outliers'}\n")

# ---- cause 1 vs 2: is the EXCESS broadband (bad errors) or structured (wrong model)? ----
print("=== Error-scale check ===")
infl = np.sqrt(redchi)
print(f"  scatter exceeds errors by factor sqrt(reduced chi2) = {infl:.2f}")
print(f"  measured residual rms = {100*np.std(resid):.3f}% vs median error = {100*np.median(dy):.3f}%")
print(f"  -> formal errors capture only photon noise; real data has ~{infl:.1f}x more scatter\n")

# residual normality after inflating errors so reduced chi2 -> 1
zc = resid/(dy*infl)
W, pW = stats.shapiro(zc)
print(f"  after inflating errors x{infl:.2f}: residuals Gaussian? Shapiro p={pW:.3f} "
      f"({'consistent with Gaussian' if pW>0.05 else 'non-Gaussian'})")

# autocorrelation of residuals: red noise?
r1 = np.corrcoef(resid[:-1], resid[1:])[0,1]
print(f"  lag-1 autocorrelation of residuals = {r1:+.3f} "
      f"({'correlated (red noise)' if abs(r1)>0.2 else 'roughly white'})\n")

print("=== Does the big chi^2 change the model ranking? (scale-invariant tests) ===")
sse1,k1 = (lambda r,k:(np.sum(r**2),k))(*[*fit(8.77,1)])
sse2,k2 = (lambda r,k:(np.sum(r**2),k))(*[*fit(17.6,2)])
F = ((sse1-sse2)/(k2-k1))/(sse2/(N-k2)); pF = stats.f.sf(F,k2-k1,N-k2)
print(f"  F-test 8.77 -> 17.6 : F={F:.2f}, p={pF:.3g}")
print("  (F-test and dBIC compare models as a RATIO of chi^2, so a uniform error")
print("   rescaling cancels exactly -> the 17.6 min preference is unaffected.)")
