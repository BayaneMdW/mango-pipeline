# Stage 6 design: boundary crossings and models

Status: validated, 2026-12-02. No implementation plan yet. Source: design session with Bayane Michotte de Welle, 2026-12-02.
Sections marked **Decided** were agreed in that session. **Default** means proposed and not objected to.
Every number below is a config setting; the values given are the defaults.

## 1. Scope

- **6a:** find magnetopause (MP) and bow shock (BS) crossings in the spacecraft data and pair each with
  OMNI.
- **6b:** retrain one gradient boosting regressor per boundary that predicts the boundary distance R from
  the solar wind, the direction and the dipole tilt.
- **Out:** applying the models to every data point (R_mp and R_bs per 5 s point) belongs to stage 7.
- **v1 reference:** `kaa:/home/michotte/These/BS_MP_models/boundaries_models_with_ML/`:
  `make_crossings_{MP,BS}.ipynb`, `Make_{MP,BS}_model.ipynb`, and
  `Python_function/My_functions/ML_boundaries_models.py` (`make_multixing_list`,
  `make_trainset_testset_from_multixing_list`). v1 found 36,540 MP and 19,444 BS crossings
  (`*_crossings_V2.pkl`), 33,563 and 19,361 after its training cuts.

## 2. v1 findings (fixed, not reproduced)

1. `*_omni_current_V2.pkl` are copies of the shifted OMNI: the assembly loop appends `poo[1]` twice instead of
   `poo[2]` (identical file sizes). Not used by the models.
2. `select_boundary` defaults (±10 min, ≥ 19 points, p ≥ 0.9) are not what ran: the calls use **±5 min,
   ≥ 9 points, p ≥ 0.85**.
3. Model provenance: `Make_MP_model.ipynb` as saved writes `MP_GBR_V2.pkl`, which exists nowhere on kaa; the
   `MP_GBR_V1.pkl` in the folder (2021-07-17) predates the notebook's last save. Model seeds were unset, so
   v1's trees cannot be reproduced.
4. Crossings used their own 1-min classifier pass with `mymodel*_1T.pkl`, files that do not exist (`.sav`
   only); the classification behind the crossings is not the one behind the served data.
5. Dipole tilt from a two-cosine formula. Compared with spacepy over 2001-01 → 2026-06 (every 2 h, 111,733
   times): difference mean −0.38°, std 1.19°, median |d| 0.99°, max 3.32°, growing with time (std 0.8° in
   2001, 1.5° in 2025); a daily wave of −1.85° (04 UT) to +1.1° (16 UT).
6. Train/test grouping leaks (§6): 5.6% of close pairs (≤ 30 min, ≤ 7.5°) fall in different groups, so
   4.8% of MP test crossings have a near-duplicate in training. The rule compares a new crossing with the
   last 3 groups only, checks time, θ and φ against possibly different members, and does not wrap φ at ±180°
   (220 close MP pairs straddle it).

## 3. Crossing detection (Decided)

At **1 min**, not 5 s: 5 s classes flicker near boundaries and would fail the monotonic test more often,
and the stage 3 models are trained on 1-min means.

1. 1-min means of the stage 2 5 s data; the **stage 3 frozen model** of the spacecraft (prediction only),
   class and probabilities per minute; 3-point median filter on the class (as v1).
2. **Pre-cuts** (crossings are training labels: a false crossing hurts more than a missing one):
   - R ≥ R_Shue1998 − 5 R_E and R ≤ R_Jelínek2012 + 10 R_E, with OMNI Pd and Bz at the same minute (dataset
     means if missing), as v1;
   - Cluster: minutes in CIS modes 5, 6, 8–14 only (the classifier's training modes; v1 used ≥ 5);
   - THB and THC end 2009-12-31 (stage 4 ARTEMIS cut).
3. **Window test (v1)**: minute t is an MP crossing (MSP ↔ MSH) or BS crossing (MSH ↔ SW) if in
   [t − 5, t + 5] min the class series makes **one clean step** between the two regions (monotonic, the other
   region's minutes masked as in v1), **≥ 9 of the 11 minutes** are classified, and the **mean probability**
   of the predicted classes is **≥ 0.85**.
   - **Note (2026-12-09):** v1 as it ran required **all 11 minutes**: its `len(dropna) ≥ 9` test is
     followed by a centred rolling sum (pandas `min_periods` = window) and `is_monotonic`, which both fail
     on any empty or masked minute (checked with pandas on kaa). **Bayane kept 9 of 11** (config
     `min_minutes`); the crossing minute t and t − 1 must both be classified, so the step is located.
4. Crossing position: the mean position over the crossing minute.
5. Training cuts (v1): X ≥ −20 R_E; BS crossings **R ≥ 6.5 R_E** (v1: R > 7).

## 4. OMNI for each crossing (Decided)

Stage 5's two-step shift (stage 5 spec §3), with the **crossing X** as target for both boundaries: Vx and
BSN_x at t give lag₁, the same at t − lag₁ give the lag, and the OMNI minute containing t − lag is used.
Crossings whose lag needed a fallback (an average in place of a missing input) are **excluded from
training** and counted in the report.

## 5. Model inputs and target (Decided)

v1's 18 inputs, so that differences from v1 come from the data, not the model:

| Group | Inputs |
|---|---|
| Shifted OMNI | Bx By Bz Np Vx Vy Vz Tp Pd Ma (GSM) |
| Derived | \|V\|, \|B\|, clock, cone (on [0°, 180°], from the OMNI stage), Pm = B²/2μ₀ |
| Direction | θ, φ of the crossing |
| Earth | dipole tilt |

- **Tilt from spacepy** (angle of the SM z axis toward the Sun in GSM), not v1's formula (§2.5). spacepy
  costs ~3.4 ms per time, so the tilt is computed on a **10-min grid and linearly interpolated**; tested on
  two weeks at 1 min: max error 0.0025°.
- β is available and not added (a later experiment).
- Target: R of the crossing (R_E).

## 6. Train/test grouping (Decided)

Crossings that are near-duplicates (same place, same solar wind, same episode) must not straddle the split,
or the test score is flattered. Two crossings are **linked** when all hold:

- great-circle angle between their directions **≤ 10°**;
- Pd within **±20%**;
- clock angle within **±45°** (difference wrapped at ±180°);
- cone angle within **±30°**;
- **≤ 4 h** apart.

Links are chained (connected components): the result does not depend on order. Crossings by different
spacecraft can share a group; same-time crossings at different places with different solar wind do not.

Tested on v1's crossings and shifted OMNI (scratch analysis, 2026-12-02):

| | MP | BS |
|---|---|---|
| v1 groups | 18,267 (largest 46) | 8,806 (largest 20) |
| this rule | 19,693 (largest 56) | 9,520 (largest 41) |
| pairs ≤ 10 min apart, ≤ 15°, similar solar wind, kept in one group | 97.9% | 98.5% |
| random pairs passing the solar wind test | 1.8% | 1.7% |

How the thresholds were chosen: time alone is a poor proxy for "same solar wind" (same-place pairs ≤ 10 min
apart have Pd ±20% and Bz ±1 nT only 63% of the time; 2–4 h apart still 21%); clock and cone angles separate
same-episode pairs from random pairs best (cone added: random matches fall 3–4×). Among the tested sets the
looser one (clock 45°, cone 30°) was kept, because a missed near-duplicate biases the evaluation while an
unnecessary grouping only makes the test slightly stricter. The angle 10° (vs 7.5°) costs 3% of groups and
keeps 98% of likely duplicates together (96% at 7.5°); wider angles gain little and widen groups (worst MP
group 30° at 10°, 37° at 12.5°).

## 7. Training and evaluation (Decided)

- sklearn `GradientBoostingRegressor`, squared-error loss, v1 hyperparameters: MP 2000 trees, BS 1500;
  max_depth 10, max_features 10, learning_rate 0.025, min_samples_split 5. **Fixed seeds** for the model and
  the splits.
- **Evaluation:** 10% of the groups held out; **50 random grouped splits** give the mean and spread of test
  RMSE and R².
- **Served model: refit on 100% of the crossings** after evaluation, with the same recipe. Its scores are
  those of the grouped splits.
- **Hyperparameter check**, once per retraining: v1's settings vs 3000 trees, depth 12, and depth 12 with 3000
  trees, on the same 50 splits. A variant is adopted only if its mean test RMSE beats v1's by more than the
  spread between splits. v1's full grid search is not repeated.
- Expect test RMSE above v1's (MP 0.77, BS 0.94 R_E): v1's grouping leaked.

## 8. Outputs and lifecycle (Default)

- Crossing lists, Parquet: time, spacecraft, boundary, position (X Y Z R θ φ), the 18 inputs, lag,
  `pairing_fallback`, group id.
- The two models, saved with their sklearn version, settings and seeds.
- **Training report** per boundary: crossing counts per spacecraft and year next to v1's; crossings
  within 1 R_E of each pre-cut limit (does a cut bite?); fallback exclusions; split scores (mean, spread);
  hyperparameter check; residuals against θ, Pd and clock angle. Read by a person, no automatic gate.
- Models are frozen per release and published on Zenodo with the crossing lists (as stage 3 §7). Retrain
  when the crossings, the stage 1–5 inputs or this recipe change. More data (2021–2026) adds crossings,
  notably for MMS1 (about 3,600 MP crossings in v1).

## 9. Amendment: error as a function of θ (Decided, 2026-12-03)

Needed by stage 8's clipping margins (stage 8 spec §5).

- After the 50 grouped splits, a **10-fold grouped cross-validation** (same groups, recipe and seeds) gives
  every crossing an out-of-fold prediction.
- Per boundary, the RMSE in 10° θ bins (≥ 30 crossings) is fitted with **RMSE(θ) = a + b · (1 − cos θ)**
  (weighted by a group bootstrap of each bin). a, b and their uncertainties are stored in the served
  model's metadata and shown in the training report with the binned RMSE and bias.
- First estimate on v1's crossings: MP a = 0.52 ± 0.01, b = 0.43 ± 0.02 R_E (overall RMSE 0.77); BS
  a = 0.64 ± 0.02, b = 0.70 ± 0.05 R_E (overall 0.99). Reduced χ² 2–3; the BS error beyond 90° exceeds the
  fit.

## 10. First crossing counts (2026-12-09)

Run on kaa over 105 spacecraft-months (THA, THB, THD, THE, MMS1, DS1; no Cluster, CSA down). OMNI
only for 2015 and 2017; elsewhere the pre-cuts used the dataset means of Pd and Bz.

| p_min | MP | BS |
|---|---|---|
| 0.80 | 6,611 | 3,357 |
| **0.85** (kept) | **6,355** | **3,292** |
| 0.90 | 5,686 | 3,130 |
| v1, same months | 6,230 | 3,433 |

- 9 rather than 11 minutes adds about 1.8% of crossings for both boundaries.
- The training cuts (§3.5) remove 1–2%.
- p_min stays 0.85 (Bayane).

### Plan defaults Q2–Q10 (Bayane, 2026-12-09)

Accepted as written in `docs/specs/2026-12-09-stage6-plan.md` (Bayane's "continue" to the implementation
tab). Departures from v1: the class median never runs across data gaps (Q3). The model takes the tilt in
radians (Q8; the distributed `tilt` stays in degrees). "Pd within ±20%" is relative to the pair's mean (Q9).

## 11. First training run (2026-12-10, partial)

Code: Tasks 1–6 on `feat/stage6` up to `7b7d7f0`; commands `crossings`, `train-boundaries`,
`boundaries-report`. Report: `kaa:~/MANGO_pipeline/output/reports/boundaries/20261210T102805/report.md`.
Crossing files also carry `precut_mp` and `precut_bs`: each crossing's distance (R_E) to the two pre-cut
limits.

- **Crossings** (same 105 spacecraft-months as §10): MP 6,354 (v1 6,230), BS 3,292 (v1 3,433). Close per
  spacecraft-year; largest gap MMS1 BS 2017–2019, 580 vs 718.
- **OMNI** exists only for 2015 and 2017 (CDAWeb down), so crossings in other years have fallback lags and
  are excluded (MP 4,431, BS 2,472). Trained on **MP 1,839 crossings (1,100 groups), BS 745 (389)**.
- **Scores** (50 grouped splits, v1 settings): MP RMSE 0.69 ± 0.12 R_E, BS 0.71 ± 0.25.
  RMSE(θ): MP a = 0.48 ± 0.02, b = 0.31 ± 0.05 (reduced χ² 4.9); BS a = 0.41 ± 0.03, b = 0.56 ± 0.16.
  Too few crossings to judge; not used for stage 8 yet.
- **Pre-cuts barely bite:** 0.7% of MP crossings within 1 R_E of R_Shue − 5, 0.7% within 1 R_E of
  X = −20; BS ≤ 0.1%.
- **Hyperparameter check (§7) cannot discriminate as specified:** with depth 10 and min_samples_split 5 the
  training MSE reaches 1e-6 R_E² by tree 1,000; trees 2,001–3,000 change predictions by ≤ 4e-5 R_E; test
  RMSE is flat from ~500 trees (one MP split: 0.4968 at 500, 0.4962 at 2,000). "3000 trees" equals v1;
  only depth 12 is a real variant. **Open design point.**
- **Needed for the real training:** stage 1+2 for every month (only the labelled months exist), OMNI for
  all years (CDAWeb), Cluster (CSA).

## 12. Rerun with full OMNI (2026-12-12)

OMNI 2000 → 2026-06 built after CDAWeb came back. Report:
`kaa:~/MANGO_pipeline/output/reports/boundaries/20261212T223417/report.md`. §7 recipe unchanged.

- Dataset means over the whole span: Pd 2.098 nPa, Bz −0.032 nT (2015 + 2017 only: 2.426, −0.120).
- Crossings, same 105 spacecraft-months (stage 1+2 exists only for the labelled months): MP 6,357
  (v1 6,230), BS 3,308 (v1 3,433). MMS1 BS 2017–2019 still 580 vs 718.

| | MP | BS |
|---|---|---|
| crossings used | 5,746 | 3,085 |
| groups | 3,595 | 1,680 |
| left out: `pairing_fallback` | 534 | 148 |
| left out: training cuts | 77 | 75 |
| grouped test RMSE (50 splits) | 0.790 ± 0.080 R_E | 1.006 ± 0.160 R_E |
| RMSE(θ) a | 0.530 ± 0.013 | 0.493 ± 0.020 |
| RMSE(θ) b | 0.411 ± 0.039 | 1.087 ± 0.086 |
| reduced χ² | 5.6 | 2.7 |

- Close to v1 (MP 0.77, BS 0.94 R_E) and to the estimate of §9 on v1's crossings (MP a 0.52, b 0.43;
  BS a 0.64, b 0.70). The first run (§11) was lower on a narrower set (THA 2015, MMS1 2017).
- **MP fit underestimates θ > 100°:** binned RMSE 1.6–2.0 R_E against a fit of 1.05–1.17. Matters for
  the stage 8 clipping margin on the nightside flanks. **Open design point.**
- Hyperparameter check as specified: 3000 trees equal v1 to 3 decimals, depth 12 slightly worse, so v1's
  settings are kept for both boundaries. The check still does not discriminate (§11); **open design point.**
- THB losses are the **X ≥ −20 training cut**, as intended (§3.5): THB 2007 MP, 41 crossings at X −20 to
  −34 (R 28–41); THB 2009 BS, 75 at X −22 to −37 (R 40–56). Its tail-phase crossings.
- `pairing_fallback` share of crossings per spacecraft: THA 9.9%, MMS1 8.8%, THD 6.0%, THB 5.2%, THE 5.1%,
  DS1 3.5%; worst months THA 2011-11 (32%) and 2015-08 (27%), where 12–26% of OMNI minutes are gap-filled.
  **Cause: BSN_x** (implementation tab, 2026-12-12). Stage 5's `lag_once` reads BSN_x at the exact
  minute t (step 1) or t − lag₁ (step 2): an absent OMNI minute makes it NaN. |Vx| is a 5-min mean of
  the finite values (fails only if the whole window is absent); Pd, Bz matter only for dayside MSP targets
  (never for crossings); gap-filled minutes are real rows. The share follows OMNI coverage (correlation
  0.51 over 89 crossing months):

  | absent OMNI minutes in the month | months | crossings | fallback share |
  |---|---|---|---|
  | ≤ 5% | 39 | 4,314 | 3.5% |
  | 5–10% | 38 | 4,214 | 8.3% |
  | 10–15% | 7 | 761 | 16% |
  | 15–20% | 4 | 342 | 17.5% |

  The rule behaves as specified. **Possible design point (stage 5 §3):** read BSN_x over the same 5-min
  window as Vx, so one absent minute does not drop a crossing (or flag a data point).
- Cluster still blocked (CSA downtime).

## 13. Decisions of 2026-12-13 (Bayane)

1. **Cluster crossings from v1's lists** while CSA is down ("for cluster just use the old data").
   - Source: v1 `MP_crossings_V2.pkl`, `BS_crossings_V2.pkl` (time, X, Y, Z); command
     `mango-pipeline import-v1-crossings` (`ca030a2`).
   - Everything after detection is ours: R, θ, φ; pre-cut distances (reported, nothing cut); the stage 5
     lag to the crossing X; the OMNI minute; tilt; the 18 inputs. Time = minute centre, as §Q2.
   - Written as normal crossing months with `source = "v1"`; `outbound`, `p_mean`, `n_minutes` null; the
     report marks them "(v1 list)". A later `crossings --sc C1` run with a Cluster classifier replaces them.
   - Counts: C1 MP 5,333, BS 5,598; C3 MP 3,601, BS 2,880; `pairing_fallback` 4–6%. Every C1 and C3 row
     of the full V2 lists (36,540 MP, 19,444 BS rows; not v1's post-cut training set). No Cluster crossing
     at X < −20; 9 Cluster MP crossings at R < 6.5 stay in (the R cut is BS only, §3.5).
   - **Departures this implies** (Cluster only, until replaced): detection by v1's classifier and window
     test as v1 ran it (11 of 11 minutes, §3.3 note), v1's CIS mode rule (≥ 5, not 5, 6, 8–14), v1's pre-cuts in place of ours.
   - **DS1 (Bayane, 2026-12-14: "do not download DS1, use the data I have"):** our 20 crossing months
     are kept (1,268 MP, 668 BS); the 10 other months come from v1's lists (607 MP, 155 BS:
     2004-05, -06, -11, -12; 2006-01, -02, -03, -04, -06, -08). Total 1,875 MP, 823 BS (v1 1,847, 831).
     `import-v1-crossings` never replaces a month holding our own crossings, even with `--force`
     (`3fe8372`).
2. **Training uses every month**, 2020–2026-06 included, and every missing month before 2020 is built
   (v1 scope minus Cluster, THC included). Stage 1+2 running on kaa through the LPP proxy (~30 processes,
   two retry passes; direct CDAWeb answered 429), then crossings, training and the report.
   - v1's crossing lists run to 2021-05, so the truly new span is 2021-06 → 2026-06.

## Notes

- spacepy 0.7's IGRF coefficients end on 2025-01-01; later times use the 2025 dipole (warning). This affects
  the tilt here and the stage 2 GSE→GSM conversion for 2025–2026 data; the error should be small over 18
  months but is not measured.
- Analysis scripts used for §2.5 and §6 were scratch files, not committed; the numbers above are their
  outputs.
