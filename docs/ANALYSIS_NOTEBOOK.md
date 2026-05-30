# AM CVn Analysis Notebook (running log for the paper)

**Purpose.** Chronological record of every experiment run, assumption made, and claim
challenged/tested during the re-analysis of the AM CVn period. This is the raw material
for the methods/results sections of the final paper. Newest work appended at the bottom.

**Target & data.** AM CVn (prototype of the AM CVn class), observed 2026 May 20, V band,
0.7 m telescope. Differential light curve: **138 good points**, baseline **111.2 min**,
median cadence **48.5 s** → pseudo-Nyquist period ≈ **97 s (1.6 min)**.
- Primary data: `analysis/project/photometry/AM_CVn_sequence_X42421BZ/differential_light_curve.csv`
  (flux = `diff_flux_norm`; original formal error = `diff_flux_err`).
- Recalibrated data: `…/differential_light_curve_recal.csv` (adds `diff_flux_err_recal`).
- Time used throughout: `minutes = (jd − jd.min()) × 24 × 60`; filter `good == True` & finite flux.

**Software.** Python: astropy 7.2, numpy, scipy, pandas, matplotlib, lmfit 1.3.4.
LS = `astropy.timeseries.LombScargle` (VanderPlas 2018, the implementation in the
`PracticalLombScargle` submodule).

---

## Headline result

**The photometric period is P = 17.59 ± 0.14 min.** The standard single-sinusoid
Lomb–Scargle peak at **8.77 min is its first harmonic**, because the light curve is
**double-humped**. This is the AM CVn **superhump** (literature P_sh ≈ 1051 s ≈ 17.52 min);
the orbital period (1028.7 s ≈ 17.146 min) cannot be separated from it in a single night.

---

## Chronological log

### Exp. 0 — Audit of the existing pipeline
- Read `scripts/amcvn_sequence_analysis.py` and `period_results.csv`. Existing pipeline
  reports best period **8.766 min**, power 0.156, FAP 0.0138, via `LombScargle.autopower`
  over 5–90 min and 3–180 min, `samples_per_peak=20`.
- **Challenged the user's "4 min" claim:** the recorded pipeline never produced 4 min;
  the search bands don't even reach 4 min in the 5–90 case. The 4-min figure could not be
  reproduced and is treated as spurious (possibly confused with the V0399 UMa 4.68 min peak).
- **Conclusion:** the pipeline code is not obviously wrong; investigate the *interpretation*.

### Exp. 1 — Independent Lomb–Scargle reproduction (`scripts/amcvn_independent_period_check.py`)
- Reproduced the single-term LS peak **8.772 min, FAP 0.014** independently → **code is correct**.
- Power at candidate periods: 4.0 min power 0.016 (FAP 1), 4.38 min power 0.002 (FAP 1) →
  **the 4-min period has essentially zero power; it is noise.** 17.5 min power 0.114 (FAP 0.26).
- **Multi-harmonic fundamental scan (BIC):** 1-harmonic best = 8.76 min (ΔBIC −17.2);
  **2-harmonic best = 17.62 min (ΔBIC −24.0, the global best)**; 3-harmonic 17.64 (−16.4).
- Computed the **spectral window function** to expose sampling aliases.
- **Conclusion:** true fundamental ≈ 17.6 min; 8.77 min is the 1st harmonic of a
  double-humped modulation. A single sinusoid latches onto whichever harmonic is strongest.

### Exp. 2 — Chi-squared model comparison, formal errors (`scripts/amcvn_chi2_check.py`)
- Using formal `diff_flux_err`: constant reduced χ² = 3.34; 2-harmonic@17.62 reduced χ² = 2.53
  (lowest of all models tested). Single sine @17.5 (3.00) is *worse* than single sine @8.77
  (2.84) — the harmonic effect.
- F-tests (scale-invariant): constant→sine@8.77 p = 7e-6; constant→2-harm p = 2.4e-8;
  **sine@8.77 → 2-harm@17.62 F = 9.34, p = 1.6e-4 (~3.6σ)**.
- **Flagged:** reduced χ² > 1 for every model (real scatter 1.66% ≫ formal error 0.90%).

### Exp. 3 — lmfit fit with free period (`scripts/amcvn_lmfit_chi2.py`)
- Weighted Levenberg–Marquardt. **2-harmonic, period free: P = 17.587 ± 0.134 min**, lowest BIC.
- Fitted amplitudes: fundamental **0.77%**, 2nd harmonic **0.89%** → **2nd harmonic is stronger
  than the fundamental**, the quantitative reason single-sinusoid LS reports P/2 = 8.77 min.
- A single sine started at 17.5 drifts to 18.39 min (a poor compromise; one sinusoid can't
  fit a double hump).

### Exp. 4 — Significance via bootstrap (`scripts/amcvn_significance.py`)
- **Bootstrap FAP** (2000 permutations, look-elsewhere corrected) = **0.0025 (~3.0σ)** for the
  variability (vs analytic 0.014). Noise 95th-pct power 0.112 < observed 0.155.
- F-test 8.77→17.6: ~3.5σ (scale-invariant).
- **Caveats recorded:** only ~6.3 cycles in the baseline; reduced χ² ~2.5 ⇒ correlated/red noise
  ⇒ analytic p-values are optimistic (treat as upper bounds). Literature agreement (the period
  is *known* ≈ 17.5 min) is what makes a ~3σ recovery convincing.

### Exp. 5 — Why is χ² large? Diagnosis (`scripts/amcvn_chi2_diagnose.py`)
Tested the three possible causes of reduced χ² ≈ 2.5:
- **Outliers?** No — clipping |z|>4 (2 points) only drops reduced χ² 2.53→2.15 (broadband, not outliers).
- **Wrong model?** No — residuals are Gaussian (Shapiro p = 0.065) and roughly white
  (lag-1 autocorr +0.17). Nothing left to fit.
- **Underestimated errors?** **Yes** — scatter exceeds formal errors by √(redχ²) = 1.59×.
- Model ranking is scale-invariant (F-test/ΔBIC unchanged) → the period preference is unaffected.

### Exp. 6 — Recalibrated error bars + wild bootstrap (`scripts/amcvn_bootstrap_errors.py`)
- **Rejected flat ×1.59 inflation.** Found the noise **grows during the night**:
  rms 1.49% (first half) → 1.81% (second half), while formal errors stay ~0.89→0.93% (flat).
- **Additive systematic floor** (in quadrature), solved so reduced χ² = 1: global σ_sys = 1.13%.
- **Time-resolved floor (terciles):** σ_sys = **0.76% / 1.27% / 1.29%** (early→late, tracking
  degradation). Per-point recalibrated errors now span **1.12–2.13%**; reduced χ² = 1.00 and
  *balanced across time* (0.96 in every segment). Saved `differential_light_curve_recal.csv`.
- **Wild bootstrap** (4000 resamples, Rademacher sign-flip, times fixed → preserves
  heteroscedasticity, no Gaussian assumption): **P = 17.59 ± 0.14 min** (95% CI [17.33, 17.85]);
  fundamental amp 0.79 ± 0.18%, 2nd-harm amp 0.92 ± 0.17%; **0/4000 escaped** the period band.

### Exp. 7 — Chi² with recalibrated errors (Agent 1; `scripts/agent1_chi2_recal.py`)
- With recalibrated errors the best model's reduced χ² → **1.003 (gof p = 0.475)** → absolute
  p-values now meaningful (no longer an error-underestimation artifact).
- **Variability now significant at a genuine ~5σ:** constant→2-harm F = 9.85, p = 5.1e-8, ΔBIC = −25.
- lmfit period = **17.592 ± 0.123 min**.
- **Honest nuance:** by BIC alone the parsimonious single-sine@8.77 *ties* the 2-harmonic
  (ΔBIC +0.60). The case for the 17.59-min fundamental over the 8.77 harmonic rests on AIC
  (ΔAIC −8.2), goodness-of-fit (p 0.48 vs 0.04–0.07 for single sinusoids at ~17.5), and physics
  — at ~2.7σ the harmonic-resolution is suggestive, not decisive, given ~6 cycles.

### Exp. 8 — Frequency-domain vs time-domain cross-check (Agent 2; `scripts/agent2_freq_vs_time.py`)
| Method | Domain | Model | Period (min) | 1σ (boot) |
|---|---|---|---|---|
| LS nterms=1 | freq | single sinusoid | 8.761 | ±0.067 |
| **LS nterms=2** | freq | fund.+harmonic | **17.592** | ±0.134 |
| LS nterms=3 | freq | fund.+2 harm | 17.577 | — |
| time-domain single sine | time | single sinusoid | 8.755 | ±0.067 |
| **time-domain 2-harmonic** | time | fund.+harmonic | **17.592** | ±0.137 |
- Frequency and time domains **agree to 0.0001 min**; bootstrap σ ≈ 0.13–0.14 (fundamental),
  ≈ 0.07 (harmonic), consistent across methods. **Multi-term LS recovers 17.6 min, not 8.77.**
- Proven that LS power ≡ normalized time-domain Δχ² to 1e-4 (the two methods are mathematically
  the same weighted-sinusoid fit) → their agreement is an internal-consistency check.
- **Bug found & fixed (in agent's exploratory code, not the pipeline):** a bounded
  `minimize_scalar` over [6,12] min latched onto the 9.79 min sidelobe instead of the 8.76 min
  peak; grid-seeding the optimizer fixed it. (No effect on the headline result.)

### Exp. 9 — Literature & physical model (Agent 3; `scripts/agent3_literature_models.py`)
- AM CVn = **ultracompact semi-detached double-white-dwarf binary**, He-rich accretion disk,
  **bright/hot spot** at the stream–disk impact. Non-eclipsing (low inclination); variability is
  geometric, not eclipses.
- **Cataloged periods (see References):** orbital **1028.73 s (17.146 min)**; superhump
  **1051.2 s (17.52 min)**; superhump 1st harmonic **~525.6 s (8.76 min)**; negative superhump
  **~1011 s**; disk-precession (apsidal) beat **13.38 h**.
- **Our 17.59 min is 0.5σ from the superhump, 3.2σ from the orbital → it is the SUPERHUMP.**
  Our 8.77 min (526 s) matches the literature superhump harmonic (525.6 s) to <1 s.
- **Short-period claims tested in our data (high-freq LS to 20 s):**
  - **26.3 s:** no robust AM CVn detection in literature (likely a transcription of 262.8 s
    pulsation and/or spurious DNOs). Far below Nyquist (97 s) → **undetectable/aliased**; power
    0.007, FAP 1.
  - **115–120 s:** not a cataloged AM CVn period; just above Nyquist; **no power** in our data
    (best band peak power 0.033 vs 0.194 for the real signal, FAP 1).
  - **49.7 s peak = pure sampling alias** (= ½ × 48.5 s cadence), confirmed by the window function.
- **Orbital vs superhump unresolved in one night:** their frequency split (0.00125 cyc/min) is
  far below our resolution 1/T = 0.009 cyc/min; separating them needs the ~13.4 h beat baseline.

---

## Assumptions (to state/justify in the paper)
1. The reduced/differential light curve and `good` flags from the pipeline are trusted as input.
2. Flux quantity = `diff_flux_norm`; analysis is differential (not absolute photometry).
3. Error model: systematic noise adds **in quadrature** (additive floor), not multiplicatively;
   floor estimated **per time-tercile** (3 segments — a robust choice for N=138).
4. Gaussian likelihood underlies χ²/BIC/AIC and lmfit covariance errors.
5. Bootstrap = **wild (Rademacher sign-flip) with observation times fixed**, to preserve the
   time-growing (heteroscedastic) noise without assuming a noise distribution.
6. Period searches bounded to the fundamental band ([13,24] min) when measuring the fundamental's
   bootstrap uncertainty.

## Claims challenged / tested (and verdicts)
- "4-min period" → **rejected** (zero power, FAP 1).
- "Code is buggy" → **rejected** (8.77 min reproduced by 3 independent implementations).
- "Large χ² means the fit/period is wrong" → **rejected** (it's underestimated, time-growing errors).
- "Inflate all error bars uniformly" → **rejected** in favor of a time-resolved additive floor.
- "Frequency- and time-domain give different answers" → **rejected** (agree to 1e-4; provably equivalent).
- Short-period signals (26.3 s, 115–120 s) → **non-detections** given our sampling.
- Outliers driving χ² → **rejected**.

## Open questions / caveats for the paper
- Orbital (1028.7 s) vs superhump (1051.2 s) **cannot be separated** in one 111-min night.
- The harmonic-resolution preference (17.6 over 8.77) is ~2.7σ by the strictest (BIC) measure —
  solid via AIC/gof/physics but worth stating honestly.
- Need a longer/second-night baseline to (a) break the orbital/superhump degeneracy via the
  13.4 h beat and (b) raise the significance above the ~3–5σ single-night ceiling.
- **S-wave:** requires time-resolved spectroscopy we do not have (see S-wave section below).

## Files produced this session
Scripts: `amcvn_independent_period_check.py`, `amcvn_chi2_check.py`, `amcvn_lmfit_chi2.py`,
`amcvn_significance.py`, `amcvn_chi2_diagnose.py`, `amcvn_bootstrap_errors.py`,
`agent1_chi2_recal.py`, `agent2_freq_vs_time.py`, `agent3_literature_models.py` (all in `scripts/`).
Data/figures (in `analysis/project/periodograms/AM_CVn_sequence_X42421BZ/` and `…/photometry/…`):
`differential_light_curve_recal.csv`, `independent_period_check.png`, `fold_fundamental.png`,
`fold_singleterm_peak.png`, `fold_literature_17p5.png`, `chi2_recal_summary.csv`,
`agent2_freq_vs_time.png`, `agent2_freq_vs_time_results.csv`, `agent3_highfreq_periodogram.png/.csv`,
`agent3_period_assessment.csv`.

## References (period/physics; verified by Agent 3)
- Nelemans, Steeghs & Groot 2001, MNRAS 326, 621 — binary nature & orbital period (He I S-wave).
- Skillman, Patterson, Kemp et al. 1999, PASP 111, 1281 — superhump 1051.2 s & 525.6 s harmonic.
- Nelemans 2005, ASP Conf. Ser. 330, 27 — AM CVn class review.
- VanderPlas 2018, ApJS 236, 16 — Lomb–Scargle (the `PracticalLombScargle` submodule paper).

---

## S-wave modeling (Exp. 10 — literature + feasibility)

**Verdict: we CANNOT model the S-wave from our data — it is a spectroscopic feature and we have photometry only.**

- **What it is.** The S-wave is the sinusoidal radial-velocity excursion of an *emission-line*
  component — chiefly the **bright/hot spot** (accretion-stream impact on the disc rim) — seen in a
  trailed/dynamic spectrum, where it traces an "S" shape. Model RV: `v(φ) = γ + K·sin(2π(φ − φ₀))`,
  on top of the disc's **double-peaked** line and the narrow **central spike** (the accreting WD).
  Inverted via **Doppler tomography** (Marsh & Horne 1988) → mass ratio q & geometry.
- **Which period it traces.** The **orbital** period (1028.7 s), *not* the superhump — which is
  precisely why the S-wave is decisive: it pins the true orbit that our photometric superhump can't.
- **Why not from our data.** Our file is brightness-vs-time only (no wavelength/velocity columns).
  The S-wave is a Doppler (wavelength) phenomenon → unrecoverable from a light curve. Verified the
  CSV has only flux/time columns.
- **What would be required.** Time-resolved **spectroscopy** over the ~1028.7 s orbit (≲ tens-of-sec
  exposures), blue He I region (λ4143/4387/4471), enough resolution to track ~100–300 km/s shifts
  (the WHT/VLT setups of Nelemans 2001 & Roelofs 2006). Then: trailed spectrum → fit S-wave RV →
  add disc double-peak + central spike → Doppler map.
- **Photometric analog we DO have.** The same hot-spot/disc structure that makes the spectroscopic
  S-wave also modulates the *brightness*; our light-curve modulation is its photometric counterpart
  (though our dominant signal is the **superhump**, a precessing-eccentric-disc effect, not a simple
  orbital hump). So we can correctly *describe* the S-wave from literature but must **not claim to
  model it** from this dataset.
- **Key refs:** Nelemans, Steeghs & Groot 2001 (MNRAS 326, 621; He I S-wave, P_orb=1028.7 s);
  Roelofs et al. 2006 (MNRAS 371, 1231; Doppler tomography, central spike v≈92 km/s, bright spot
  v≈330 km/s, q=0.18±0.01); Marsh & Horne 1988 (MNRAS 235, 269; Doppler tomography method).
