# Stage 7 design: boundary distances

Status: validated, 2026-12-02. No implementation plan yet. Source: design session with Bayane Michotte de Welle, 2026-12-02.
Sections marked **Decided** were agreed in that session. **Default** means proposed and not objected to.
Every number below is a config setting; the values given are the defaults.

## 1. Scope

- **In:** apply the stage 6 frozen boundary models to the 5 s points and add, per point, the predicted
  magnetopause and bow shock distances in the point's direction, the normalised distance and the dipole tilt.
- **Out:** coordinate frames (SWI, SM) and normalised positions (points moved between mean boundaries): they
  are rotations and rescalings of stored values, done at serving (stage 9) or by a helper function. The
  aberration correction (v1: Vy − 29.8 km/s) is a frames question and moves to stage 9.
- **v1 reference:** `kaa:/home/michotte/These/Datasets/Preprocessing/Changement_coord/MSH_GSM_to_SWI.ipynb`,
  `MSP_GSM_to_SM_normalised.ipynb`, and the assembly in `Articles/5_dataset/make_big_dataset_*.ipynb`.

## 2. v1 findings (fixed, not reproduced)

1. Two R_norm in the MSH data: the served `R_norm` is recomputed in assembly from raw positions, unclipped,
   while the normalised positions use a clipped one ([−0.1, 0) → 0, (1, 1.1] → 1, outside dropped). A row
   can have R_norm = 1.4 and no normalised position.
2. Data selection hidden in normalisation: the MSP notebook cuts Np ≤ 2 cm⁻³ (stage 4 decided no density
   cuts) and drops R/R_mp < 0.75; the MSH notebook drops R_norm outside [−0.1, 1.1] and X < −20 R_E.
3. The boundary models were loaded from two paths (`../boundaries_models/` for MSH,
   `Statistical_study_MSH/boundaries_models/` for MSP), the likely origin of the two different
   `MP_GBR_V1.pkl`.
4. Aberration: the −29.8 km/s Vy correction is applied to the spacecraft velocity, not to the OMNI
   velocity that defines the SWI X axis. To check against the OMNI documentation in stage 9.
5. Tilt from v1's two-cosine formula (stage 6 spec §2.5).
6. The MSP SM rotation is computed and not served (served MSP positions are GSM).

## 3. Columns (Decided)

Added to each spacecraft's 5 s table (the per-spacecraft master tables, which keep every row; stage 8 cuts
the MSP, MSH and SW datasets from them). No row is dropped.

| Column | Meaning | Filled on |
|---|---|---|
| `R_mp` | magnetopause distance in the point's direction (R_E), MP model | every row with inputs |
| `R_bs` | bow shock distance in the point's direction (R_E), BS model | every row with inputs |
| `R_norm` | MSH: (r − R_mp)/(R_bs − R_mp); MSP: r / R_mp; unclipped | `region` MSH or MSP |
| `tilt` | dipole tilt (degrees), spacepy, 10-min grid linearly interpolated (stage 6 spec §5) | every row |
| `boundary_models_crossed` | R_bs ≤ R_mp: both predictions untrustworthy | rows with both values |

- **Model inputs** (stage 6 spec §5): OMNI at **t − lag** with the row's `lag` (stage 5, now on every row,
  stage 5 spec §7), the point's θ and φ, and the tilt. One rule for every row, including SW and not-selected
  points, so `lag` and the inputs of a row always agree, and the models get the kind of input they were
  trained on. (An earlier decision fed SW points OMNI at t; replaced once every row got a lag.)
- **R_norm** has one definition and is never clipped; limits such as v1's [−0.1, 1.1] or 0.75 are queries
  for users, not cuts. SW rows get no R_norm (upstream of the shock it is only "> 1"); r − R_bs is derivable.

## 4. Where the models are not applied (Decided)

- **X < −20 R_E:** `R_mp`, `R_bs` and `R_norm` stay empty. No training crossing lies there (stage 6 cut),
  and the trees would only repeat their edge values.
- **No OMNI minute** at t − lag: the three columns stay empty.
- **`pairing_fallback` rows:** computed normally; the flag on the row says some inputs were averages.
- **R_bs ≤ R_mp** (the two independent models cross, possible on the far flanks or in extreme solar wind):
  the predictions are considered untrustworthy, `R_norm` stays empty, `boundary_models_crossed` is true.
  Both R values are kept so users can see them.

## 5. Report and lifecycle (Default)

- Report: counts of empty values per reason (X < −20, no OMNI, models crossed); count of
  `boundary_models_crossed`; R_norm distributions per region and spacecraft; R_mp against Shue 1998 at the
  subsolar point; agreement with v1's served `R_norm` on a common sample (diagnostic only).
- The columns are recomputed whenever the stage 6 models change (once per release).
