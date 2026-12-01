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
