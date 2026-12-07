# Stage 4 design: region selection

Status: validated, 2026-12-01. No implementation plan yet. Source: design session with Nicolas Aunai, 2026-12-01.
Every number below is a config setting; the values given are the defaults.

## 1. Scope

- **In:** decide, for every 5 s point of every spacecraft, whether it is kept as magnetosphere (MSP),
  magnetosheath (MSH) or solar wind (SW). The decision uses the stage 3 class and probability, the
  Cluster CIS mode, the position and OMNI.
- **Out:** solar wind pairing / propagation (stage 5), crossings and boundary models (stage 6).
- **v1 reference:** notebooks in `kaa:/home/michotte/These/Datasets/Preprocessing/Region_selection/`
  (`MSH_data_preprocessing_new_model`, `MSP_data_preprocessing_new_model-Copy1`,
  `SW_data_preprocessing_new_model`, `SW_data_selection`).

## 2. Rules (Decided)

A point is selected as region R when all of these hold:

1. **Class:** the stage 3 class (5 s prediction, 3-point median-filtered) is R. There is no 1-min / 5 s
   agreement check (v1 required one for MSH and MSP).
2. **Probability:** the stage 3 probability of R is at least **0.9**, for all three regions (v1: MSH 0.9, SW 0.95,
   MSP none).
3. **No density thresholds** (v1 had MSP Np ≤ 3 cm⁻³ and MSH Np ≥ 3 cm⁻³).
4. **Cluster CIS mode** (stage 3 spec §5): MSP and MSH need mode 6 or 8–14, SW needs mode 0–5. Modes 7 (PROM) and
   15 (calibration) are always rejected. v1 used ≥ 5 for MSP/MSH and ≥ 8 for SW, and the SW filter was inverted.
5. **Distance:** R_sc ≥ R_MP − **5 R_E**, with no outer limit, for all regions. R_MP is the Shue et al. (1998)
   magnetopause in the spacecraft's direction, driven by OMNI Pd and Bz at the same timestamp (no
   propagation, as v1). Where OMNI is missing, use the mean Pd and Bz over the dataset (as v1), and mark the
   point. v1 also had an outer limit R_BS(Jelínek 2012) + 10 R_E for MSP/MSH and + 100 R_E for SW, with
   lower margin 1 R_E for SW. Both are dropped, so the bow shock model is not used at this stage.
6. **ARTEMIS cut:** THB and THC are dropped after **2009-12-31** (as v1), with a per-probe end date.

## 3. Output (Decided)

No copies of the data (v1 wrote three per-region tables). Columns are added to each spacecraft's 5 s table:

- `region`: MSP / MSH / SW, or empty when the point is not selected.
- `reject`: the first rule that rejected the point (`class` is not used; one of `mode`, `proba`,
  `distance`, `artemis`), empty when selected.
- `omni_fallback`: true when R_MP used the dataset-mean Pd/Bz.

Later stages read only the points with `region` set. The rejection codes give per-rule counts in the
report. One check for the first run: count MSH points more than 10 R_E beyond the model bow shock (the
foreshock risk raised when the outer limit was dropped).

## Notes

- v1 provenance: the SW selection used Ambre Ghisalberti's models for C1 and MMS
  (`/DATA/ghisalberti/Classification_regions/models_for_region_labelling/modelC1_1T_Ambre.pkl`,
  `modelmms_1T_Ambre_v2.pkl`), and MSH/MSP used `mymodel*_1T.pkl`. This is not relevant since we retrain
  (stage 3).
- There was a dedicated ARTEMIS model somewhere (Nicolas), a possible later extension.

## 4. Implementation choices (plan `2026-12-07-stage4-plan.md`, S1–S6; Default)

- **Output files (S4):** stage 4 writes its own month files `selection/sc=/year=/YYYY-MM.parquet` with `time`,
  `region` (MSP/MSH/SW or null), `reject` (artemis/mode/proba/distance or null), `omni_fallback`, joined to
  the spacecraft tables on `time` (as stage 3). This is how §3's "columns added" is stored.
- **Rule order for `reject` (S2):** artemis → mode → proba → distance (replaces the order of §2). Only the
  reason recorded for a point failing several rules changes; the selected points are the same.
- **OMNI fallback (S1, S3, S5):** one mean Pd and Bz per release, from OMNI minutes that were not gap-filled,
  in `omni/means.json` (stage 5 reads the same file). `omni_fallback` is set on every row with no OMNI
  minute, also when an earlier rule rejected it. A missing OMNI month does not stop selection.
- The probability threshold is compared in float32 (stage 3's precision): a point at exactly 0.9 is kept.
- Boundary models from spok 0.1.1 (approved by Bayane, 2026-12-07), behind `science/boundaries.py`.

## 5. First run: THA 2015 (2026-12-07, kaa, `feat/stage4` `e806076`)

OMNI means from 2015 only (provisional, to rebuild when OMNI is complete): Pd 2.474 nPa, Bz −0.109 nT.

| | points | share |
|---|---|---|
| MSP | 1,906,220 | 30.8 % |
| MSH | 818,094 | 13.2 % |
| SW | 45,859 | 0.7 % |
| rejected `distance` (R < R_mp − 5 R_E: THA's inner orbit) | 3,349,540 | 54.1 % |
| rejected `proba` | 73,852 | 1.2 % |
| rejected `mode`, `artemis` | 0 | – |
| **total** | **6,193,565** | |

- `omni_fallback` on 10.7 % of points (OMNI 2015 gaps). 6 s for the year.
- R/R_mp (Shue) of selected points: MSP 93 % in 0.5–1, 5.9 % in 1–1.1, 1.0 % in 1.1–1.5; MSH 97 % in
  0.9–1.5, 3 % below 0.9; SW 99 % in 1.1–2.
- **Foreshock check:** 0 of 818,094 MSH points beyond Jelínek 2012 + 10 R_E. THA's apogee is too close to
  test it; the check matters for MMS, Cluster and the far flanks.
- v1 comparison: §6.

## 6. Comparison with v1 (Decided with Bayane, 2026-12-07; diagnostic only)

- **Reference:** v1's served tables, `kaa:/home/michotte/These/Articles/5_dataset/{Magnetosphere,Magnetosheath,SolarWind}_dataset.pkl`
  (files dated 2026-04-20 / 2025-10-31). Rows 84,305,926 / 50,655,590 / 17,034,753, exactly the article's
  Table 4; 2001-02-02 → 2021-05-27; SC C1 C3 DS1 MMS THA–THE. Read once; only (`time`, `SC`) kept, in
  `kaa:~/MANGO_pipeline/v1_regions/{MSP,MSH,SW}.parquet`.
- **v1 stamps the 5 s bin start**, ours the centre: v1 time + 2.5 s puts 100.0 % of v1's THA 2015 points on our
  grid (MSP 1,765,556 of 1,765,973; MSH 811,539 of 811,725; SW 41,325 of 41,325), + 0 s none. `MMS` → `MMS1`.
- Config `stage4.toml [v1]`: `regions_dir`, `time_offset_s = 2.5`, `sc_names`, v1 density cuts (MSP Np ≤ 3,
  MSH Np ≥ 3 cm⁻³) for the report only.
- **Report** per v1 region over the same spacecraft-months: v1 points on our grid; same region, other region,
  or rejected per rule; our selected points absent from v1, and how many of them fail v1's density cut.
- Expected differences (not bugs): no MSP probability threshold, density cuts, outer Jelínek limit and 1-min/5 s
  agreement in v1; v1's inverted Cluster SW mode filter.

### Results (2026-12-07, kaa, code `a1b1006`; THA 2015 + MMS1 2017-01, 09–12: 17 months, 7,577,378 points)

OMNI means rebuilt from 2015 + 2017 (provisional): Pd 2.426 nPa, Bz −0.120 nT.

| | points | MSP | MSH | SW | rej. proba | rej. distance | OMNI fallback |
|---|---|---|---|---|---|---|---|
| MMS1 2017 | 1,383,813 | 17.8 % | 47.5 % | 27.1 % | 2.8 % | 4.8 % | 8.7 % |
| THA 2015 | 6,193,565 | 30.8 % | 13.2 % | 0.7 % | 1.2 % | 54.1 % | 10.7 % |

- Foreshock check: 4 of 1,474,811 MSH points beyond Jelínek 2012 + 10 R_E (all MMS1).
- R/R_mp of selected points: MSP 90.6 % in 0.5–1, 9.2 % in 1–1.5; MSH 85.5 % in 1–1.5, 10.1 % below 1; SW
  79.5 % in 1.5–3, 20.4 % in 1.1–1.5.

v1 points matched on (SC, time + 2.5 s), same spacecraft-months; 100.0 % of v1 points fall on our grid:

| v1 region | v1 points | same region | other region | rejected proba | rejected distance | ours, not in v1 | of which fail v1's Np cut |
|---|---|---|---|---|---|---|---|
| MSP | 2,004,186 | 98.2 % | 0.0 % (533) | 0.8 % | 1.0 % | 183,832 | 77.8 % (Np > 3) |
| MSH | 1,383,845 | 97.8 % | 0.3 % (3,520) | 2.0 % | 0.0 % (5) | 121,793 | 2.8 % (Np < 3) |
| SW | 417,776 | 98.2 % | 0.2 % (1,040) | 1.6 % | 0.0 % (6) | 10,137 | – |

- About 98 % of v1's points are kept as the same region; nearly all the others are lost to p ≥ 0.9.
- Our extra MSP (9.2 % of v1's count) is mostly the Np > 3 cm⁻³ points v1 cut. Our extra MSH (8.8 %) is not
  explained by the density cut; presumably v1's outer Jelínek limit and 1-min/5 s agreement (not verified).
- No ARTEMIS or mode rejections in this set (no THB, THC or Cluster).

