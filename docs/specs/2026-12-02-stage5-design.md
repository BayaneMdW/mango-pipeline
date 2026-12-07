# Stage 5 design: solar wind pairing

Status: validated, 2026-12-02. No implementation plan yet. Source: design session with Bayane Michotte de Welle, 2026-12-02.
Sections marked **Decided** were agreed in that session. **Default** means proposed and not objected to.
Every number below is a config setting; the values given are the defaults.

## 1. Scope

- **In:** give every magnetosheath (MSH) and magnetosphere (MSP) point selected by stage 4 the OMNI solar
  wind that drove it, shifted in time from the bow shock nose, and store the lag used.
- **Every row gets a lag** (amended 2026-12-02, §7): SW and not-selected points get `lag` and
  `pairing_fallback` too, so the per-spacecraft tables can be read across region changes and the stage 7
  models can run on every row. Only MSH and MSP points get the paired `omni_*` columns: SW points are
  **not paired for now** (Decided). v1 computed a pairing for SW points but did not serve it.
- **Inputs:** the OMNI 1-min stage (stage 1–2 spec §8), the spacecraft 5 s tables with positions and the
  stage 4 `region` column.
- **v1 reference:** `OMNI_Safrankova(...)`, identical in the four notebooks of
  `kaa:/home/michotte/These/Datasets/Preprocessing/Region_selection/` (cell "def OMNI_Safrankova"), called
  with `dtm=2, sampling_time='5S'` on the 5 s nearest copy of OMNI
  (`OMNI_data_5S_2000_2021.pkl`, `OMNI_X_BS_5S_2000_2021.pkl`). Served through
  `Articles/5_dataset/make_big_dataset_{magnetosheath,magnetosphere}.ipynb` as 11 columns
  `Bx_imf … Ma_sw` plus `SW_pairing`. The SW pairing is commented out in assembly; the unshifted
  `omni_current` was computed and never served.

## 2. What v1 did

```
lag₁ = (BSN_x(t) − X_sc) · 6371 / (−406.2)            # first guess, sign wrong
Vx   = |Vx| rolling 5-min centred mean, read at t − lag₁ (= t + |lag₁|)
lag  = (BSN_x(t) − X_sc) · 6371 / Vx                   # NaN Vx → 406.2
OMNI row at (t − lag) rounded to 5 s
BSN_x missing → 13.45 R_E
```

Review of v1's choices (2026-12-02):

| v1 choice | Verdict |
|---|---|
| First guess with `vx_median = −406.2` | **Bug.** lag₁ has the wrong sign, so Vx is read about 2·lag away from the right time. Small effect (dayside lag ≈ 1 min is inside the 5-min mean; tail lag ≈ 9 min gives a few % on the lag). Fixed (§3). |
| R_E = 6371 km | Inconsistent with the rest of the pipeline (6378.16 km); 0.1 % on the lag. Changed. |
| BSN_x read at t, not at the lagged time | A defensible choice with negligible effect. Replaced by the two-step rule (§3). |
| BSN_x missing → 13.45 R_E, no flag | Value kept; now flagged (§5). |
| `dtm=2` called "±2 min" | The window is (2·2+1) = 5 min, i.e. ±2.5 min. Kept, named correctly. |

## 3. Method (Decided)

v1's ballistic shift is kept: along X only, with the upstream |Vx|. OMNI is already propagated to the bow
shock nose by NASA; this stage adds the hop from the nose to a target X. A finer model (tilted phase
fronts, slowed magnetosheath flow) was considered and not adopted: the hop is 1–2 min on the dayside and
the extra model choices are hard to validate. `lag` is stored so that users can redo the pairing.

**Target X:**

| Region | X_target |
|---|---|
| MSH | X_sc, the spacecraft X |
| MSP, dayside (X_sc > 0) | X_mp = R_mp(θ_sc, φ_sc) · cos θ_sc: the Shue et al. (1998) magnetopause in the spacecraft's direction, with spok `mp_shue1998(theta, phi, Pd=…, Bz=…, coord_sys='spherical')[0]` as v1 stage 4 |
| MSP, nightside (X_sc ≤ 0) | X_sc, the spacecraft X (amended 2026-12-03, §8; was 0) |
| SW, or not selected by stage 4 | by the stage 3 predicted `class` (on every row): class MSP → the MSP rule above; class MSH or SW → X_sc (§7) |

The MSP target is continuous at the terminator: X_mp = R_mp · cos 90° = 0 = X_sc there. θ, φ are the stage 2 position angles
(θ from +X, φ around X).

**Two steps:**

```
step 1, inputs at t:        Vx, Pd, Bz, BSN_x at t           → X_target₁ → lag₁ = (BSN_x − X_target₁) · R_E / |Vx|
step 2, inputs at t − lag₁: Vx, Pd, Bz, BSN_x at t − lag₁    → X_target  → lag  = (BSN_x − X_target)  · R_E / |Vx|
paired OMNI = OMNI minute containing t − lag
```

- t is the 5 s bin centre (stage 1–2 spec §4). R_E = 6378.16 km.
- Vx is the 5-min centred mean of OMNI |Vx| (v1's window). Pd, Bz and BSN_x are read as single minutes.
- Pd and Bz enter only the MSP dayside target. MSH uses Vx and BSN_x only.
- The sign follows from the geometry: a point behind the nose (X_target < BSN_x) gets earlier OMNI. A
  negative lag (X_target > BSN_x) is kept as is.

**Missing inputs** (at t in step 1, at t − lag₁ in step 2) are replaced by averages, and the point is flagged
(§5):

| Input | Fallback |
|---|---|
| \|Vx\| | 406.2 km/s (v1's value, fixed in config) |
| Pd, Bz | dataset means, the same values as stage 4's Shue fallback |
| BSN_x | 13.45 R_E (v1's value) **Default** |

## 4. Reading OMNI (Decided)

OMNI is read at the **minute that contains t − lag**, with no interpolation. OMNI HRO stamps the start of the
averaged minute and gives the arrival time at the bow shock nose (stage 1–2 spec §8), so the minute
stamped T covers [T, T + 60 s), and that minute is the nearest one by its centre. The paired values are real OMNI values,
at most ±30 s from t − lag. Interpolation was rejected: it invents values across sharp changes (shocks,
IMF rotations) and blurs the meaning of OMNI's `filled` flag. If that minute is absent from the OMNI stage
output, the OMNI columns of the point stay empty.

## 5. Output (Decided)

No copies (as stage 4): columns are added to each spacecraft's 5 s table. The `omni_*` columns are filled
only where `region` is MSH or MSP; `lag` and `pairing_fallback` are filled on **every row** where OMNI is
available (§7).

| Column | Content |
|---|---|
| `omni_Bx omni_By omni_Bz` | IMF, GSM (nT) |
| `omni_Np` | proton density (cm⁻³) |
| `omni_Vx omni_Vy omni_Vz` | velocity, GSM (km/s) |
| `omni_T` | temperature (K) |
| `omni_Pd` | flow pressure (nPa) |
| `omni_Beta`, `omni_Ma` | plasma beta, Alfvén Mach number |
| `omni_cone`, `omni_clock` | IMF angles (degrees), from the OMNI stage |
| `omni_filled` | the OMNI minute was gap-filled in stage 2 |
| `lag` | final lag (s) |
| `pairing_fallback` | an average replaced a missing Vx, Pd, Bz or BSN_x in either step |

- The 11 v1 quantities are kept under one `omni_` prefix (v1: mixed `_imf` and `_sw` suffixes).
- v1's `SW_pairing` is not needed: an empty `omni_Np` says the same.
- `BSN_x` and X_target are not stored: they can be recomputed, and the tables hold more than 100 M rows.

## 6. First-run report (Default)

Per region and spacecraft: lag distribution; fraction of points with `pairing_fallback` and with
`omni_filled`; fraction left unpaired; dayside MSH vs MSP lags. For the diagnostic only, compare with v1's served
`*_OMNI_safran.pkl` on a common sample (expected differences come from the target X, the step-1 fix and
the 1-min reading).

## Notes

- **Dependency:** spok becomes a dependency (Shue 1998), shared with stage 4.
- A possible later extension: store the paired `omni_*` columns on SW rows too (they already get a lag). Comparing in-situ SW with shifted OMNI would validate the
  shift itself.

## 7. Amendment: a lag on every row (Decided, 2026-12-02)

Decided while designing stages 7–8: the distributed datasets are three region tables (MSP, MSH, SW) cut from
per-spacecraft master tables that keep every 5 s row, and Bayane wants the master tables readable per
spacecraft across region changes.

- `lag` and `pairing_fallback` are computed for **every row** with OMNI, by the same two-step algorithm (§3).
- The target X of a row whose stage 4 `region` is empty (rejected: probability, mode, distance, ARTEMIS) or SW
  comes from the stage 3 predicted `class`, present on every row: class MSP → magnetopause rule (Shue dayside,
  X_sc nightside, §8); class MSH or SW → the spacecraft X. A SW point upstream of the nose gets a negative lag
  (later OMNI), as it should.
- Example: a class-MSP point rejected for probability at X = −15 R_E gets the nightside MSP target X_sc
  (§8): lag ≈ (13 + 15) · 6378 / 400 ≈ 7.4 min (it was ≈ 3.5 min with the former target X = 0).
- The stage 7 boundary models use OMNI at t − lag on every row (stage 7 spec), so `lag` and the model inputs
  of a row always agree.

## 8. Amendment: nightside MSP propagated to the spacecraft X (Decided, 2026-12-03)

- **Change:** the nightside MSP target (X_sc ≤ 0) is the spacecraft X, no longer 0. The solar wind is
  propagated past the terminator down the tail to the point's own X, as for MSH points. The dayside rule
  (Shue magnetopause in the spacecraft's direction) is unchanged.
- **Why:** stopping at X = 0 gave every tail point the solar wind that reached the terminator, whatever its
  distance behind it: a lobe point at X = −25 R_E got the same lag as one at X = −1 R_E. With X_sc, the
  lag grows with the distance down the tail (about 16 s per R_E at 400 km/s).
- **Effect:** nightside MSP lags get longer by |X_sc| · R_E / |Vx| (≈ 4 min at X = −15 R_E,
  400 km/s). Dayside MSP, MSH and SW are unchanged. The rule applies to every row whose target follows
  the MSP rule: `region` MSP, and rejected or SW rows of stage 3 `class` MSP (§7).
- The target stays continuous at the terminator (both rules give 0 there). Pd and Bz still enter only the
  dayside MSP target.


## 9. Implementation choices (plan `2026-12-07-stage5-plan.md`, P1–P6; Decided by Bayane, 2026-12-07)

- **P1 Output files:** stage 5 writes its own month files `pairing/sc=/year=/YYYY-MM.parquet` (`time`, `lag`
  float32 s, `pairing_fallback`, `omni_Bx … omni_clock`, `omni_filled`), joined on `time` (as stages 3–4).
- **P2 |Vx| window:** mean over the minutes present among the 5 (minute ± 2); 406.2 km/s only when all 5 are
  missing.
- **P3 Month edges:** OMNI is read from the point's month and both neighbours, since lags and the window cross
  month edges; their checksums are inputs of the month.
- **P4 Lag coverage:** `lag` is set on every row with a finite position, also where OMNI is entirely missing
  (all inputs from fallbacks, flagged). This extends §5/§7 ("every row where OMNI is available"). `omni_*`
  stay empty when the minute at t − lag is absent.
- **P5 `pairing_fallback`:** Vx and BSN_x fallbacks always count; Pd and Bz only where the dayside MSP target
  used them.
- **P6 Target:** from the stage 3 `class` on every row. Stage 4 `region` equals `class` wherever set, so this is
  the §3/§7 rule; `region` only decides which rows get `omni_*`.

## 10. First run: THA 2015 + MMS1 2017-01, 09–12 (2026-12-07, kaa, `feat/stage5` `1edfe82`)

7,577,378 rows in 12 s; 318 tests pass.

| | median lag (min) | p5–p95 | `pairing_fallback` | day / night median |
|---|---|---|---|---|
| THA MSP | 1.64 | 0.70–3.55 | 14.5 % | 1.54 / 3.47 |
| THA MSH | 0.85 | 0.17–2.39 | 7.7 % | 0.84 / 3.54 |
| THA SW | 0.08 | −0.36–0.56 (35.7 % negative) | | |
| THA not selected | 4.04 | | | |
| MMS1 MSP | 3.48 | 0.62–7.10 | 12.4 % | 1.00 / 5.21 |
| MMS1 MSH | 2.39 | 0.23–5.85 | 6.3 % | 0.72 / 4.35 |
| MMS1 SW | 0.75 | (31.2 % negative) | | |
| MMS1 not selected | 4.89 | | | |

- Nightside MSP lags grow with the distance down the tail, as intended by §8.
- MSH/MSP rows left unpaired (OMNI minute absent): 6–14 %, consistent with the ~11 % of 2015 OMNI minutes
  absent; MSP is higher because its lags are longer.
- Paired with a gap-filled OMNI minute: ~19–20 %, equal to OMNI's own filled share (20.6 % in 2015, 20.4 %
  in 2017).
- Negative SW lags are expected: SW points sunward of the bow shock nose get later OMNI.

### Comparison with v1 (2026-12-07, code `b9301c3`; diagnostic, report only)

- **Source:** v1's served `Magnetosheath_dataset.pkl` and `Magnetosphere_dataset.pkl` (the 11 OMNI columns and
  `SW_pairing`), extracted read-only to `kaa:~/MANGO_pipeline/v1_pairing/{MSH,MSP}.parquet`; v1 time + 2.5 s
  (stage 4 spec §6). The `*_OMNI_safran.pkl` files of §1/§6 are per spacecraft under
  `These/Datasets/Preprocessed_data/`, not in `Articles/5_dataset`; the served tables were used instead.
- **Method:** v1 stored no lag. For each matched point, v1's OMNI minute is the minute nearest ours (± 20 min)
  whose Bz, Np, Vx equal v1's values (tolerances 0.005, 0.005, 0.05). Δ = v1 minute − ours; Δ > 0 means v1
  used later OMNI (a shorter lag).

| v1 region | v1 points | v1 paired | we paired | both | Δ = 0 | Δ = +1 | Δ = −1 | \|Δ\| ≥ 2 | no exact match |
|---|---|---|---|---|---|---|---|---|---|
| MSH | 1,383,845 | 90.5 % | 91.1 % | 1,217,345 | 23.6 % | 16.7 % | 0.0 % | 0.0 % | 59.7 % |
| MSP | 2,004,186 | 83.8 % | 85.0 % | 1,633,469 | 36.7 % | 11.9 % | 2.2 % | 0.0 % | 49.3 % |

- Where v1's minute is found, it is ours or the next one, never further (found points: MSH 59 % Δ = 0, 41 %
  Δ = +1; MSP 72 % / 23 % / 4 % Δ = −1). Main source of Δ = +1: v1 read a 5 s nearest copy of OMNI, i.e. the
  minute whose **start** is nearest t − lag; we read the minute **containing** t − lag (§4), so v1 lands one
  minute later about half the time. Smaller contributions: v1's first-guess sign bug and the new MSP target.
- "No exact match" (50–60 %) is a difference in OMNI **values**, not in lags: on THA 2015-03 MSH the unmatched
  values are close to, but not equal to, the minutes around ours (e.g. Np 13.49 vs 13.41), with the minute
  structure intact; B and plasma differ independently (match 71 % and 66–68 %); interpolation explains 0.2 %;
  gap-filled minutes are barely over-represented. Likely cause: the product, v1 used `OMNI_HRO_1MIN` (its 2021
  copy `OMNI_data_5S_2000_2021.pkl`) and we use `OMNI_HRO2_1MIN` (stage 1–2 spec §8), plus OMNI reprocessing
  since 2021. Not proven (v1's 5 s file not opened).
- Paired shares agree: v1 90.5 % / 83.8 %, ours 91.1 % / 85.0 %.
