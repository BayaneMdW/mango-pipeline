# Stage 3 design: region classifiers

Status: validated, 2026-12-01. Implementation plan: `2026-12-03-stage3-plan.md` (defaults [P1]–[P6] to confirm). Source: design session with Nicolas Aunai, 2026-12-01.
Sections marked **Decided** were agreed with Nicolas. **Default** means taken from v1 and not objected to.

## 1. Scope

- **In:** train one region classifier per mission on hand labels, apply it to the 5 s data from
  stages 1+2, and write per-point classes and probabilities plus a training report.
- **Out:** region selection and its physical conditions (stage 4), and where mode rules are applied to
  selected data (stage 4, §5 below records them).
- **v1 reference:** B. Michotte de Welle's notebooks on `kaa`,
  `/home/michotte/These/Classification_regions/1T_{themis,MMS,cluster…_using_status,doublestar}_model_classification_regions.ipynb`,
  and `select_region_data` in `/home/michotte/These/Python_function/My_functions/preprocessing_data.py`.
- Classes: 0 magnetosphere (MSP), 1 magnetosheath (MSH), 2 solar wind (SW).

## 2. Retrain, same recipe as v1 (Decided)

v1's saved models (`mymodel*_1T.sav`, 2022-07-16) are **not reused**. Their inputs were cleaned
differently (physical thresholds and a median filter; we now use a 3-point median, stage 1–2 spec §9 D6; THEMIS B was `fgs_gsmQ`), and
2022 sklearn pickles may not load. The models are retrained inside the package with v1's recipe, and
only the input data changes.

- **Algorithm:** sklearn `GradientBoostingClassifier`, with a **fixed `random_state`** (v1 set none, so
  runs were not reproducible).
- **Inputs:** `Bx By Bz Np Vx Vy Vz Tp` (GSM, the stage 2 columns), 1-min means. **No position.** The stage 6
  boundary models are fitted on where these regions are found, so position as an input would be circular.
- **Order and settings (v1):**

| Model | Labels (kaa `Classification_regions/label_region/`) | Settings |
|---|---|---|
| THEMIS | Nguyen `classification_region_GN_and_PPF/regions_thb.csv`, `MSH_event_themisB_2008_2009.csv`, `MSP_NightSide_2008_2009_THB.csv`, `SW_event_themisB_2008_2009.csv`, `regions_tha.csv`; Michotte de Welle `mylabel/label_THE_2018.csv`, `mylabel/label_THD_2013.csv` | max_depth 8, max_features 8, learning_rate 0.025, min_samples_split 10, n_estimators 1000 |
| MMS | `mms_region_labels_v2.csv`, `mylabel/label_MMS_2016.csv` | warm start `init=THEMIS model`; max_depth 8, max_features 8, lr 0.01, min_samples_split 25, n_estimators 250 |
| Cluster | `labels_C1_Gautier_Bayane_and_Ambre.csv` (C1 only) | warm start; max_depth 8, max_features 8, lr 0.025, min_samples_split 25, n_estimators 250 |
| Double Star | `classification_region_GN_and_PPF/regions_tc.csv`, `mylabel/label_DS_2004.csv`, `mylabel/label_DS_2007.csv` | warm start; max_depth 8, max_features 8, lr 0.01, min_samples_split 25, n_estimators 250 |

- **Train/test split (v1, per mission; amended 2026-12-03, §8 P1):** per class, cut the labelled minutes
  (time-sorted) into N contiguous blocks and hold out 25% of the blocks
  (`train_test_split(..., test_size=0.25, random_state=seed)`), then shuffle (`random_state=0`):
  THEMIS N = 400, seed 42; MMS 250, seed 13; Cluster 250, seed 42; Double Star 200, seed 42.
- **Labels** are copied from kaa and published on Zenodo with the models (global Q5).
- **One clean label file per model (Decided, 2026-12-03, Bayane).** The 13 source files (mixed formats:
  minute lists with or without header, intervals with text labels, one-class event lists) are consolidated
  **once** into one file per mission model, which training reads and Zenodo publishes:
  `labels_themis.parquet` (THA, THB, THD, THE), `labels_mms.parquet` (MMS1), `labels_cluster.parquet` (C1),
  `labels_doublestar.parquet` (DS1). Same columns in each:

  | Column | Content |
  |---|---|
  | `time` | start of the labelled minute, UTC |
  | `SC` | spacecraft of the mission (e.g. THA, THB, THD, THE in the THEMIS file) |
  | `region` | uint8: 0 MSP, 1 MSH, 2 SW |
  | `source` | the source file the label came from (dictionary-encoded) |

  - One row per (`SC`, `time`), sorted by `SC` then `time`; intervals expanded to minutes
    (`date_range(begin, end, freq='1min').round('1min')`); duplicates removed. **A minute labelled differently
    by two sources is removed** (Decided 2026-12-03; v1 kept the first source's label). On the configured
    sources this removes 29 THB minutes: `regions_thb.csv` vs `MSH_event_themisB_2008_2009.csv` (5 minutes,
    2008-11-12, MSP vs MSH) and vs `MSP_NightSide_2008_2009_THB.csv` (24 minutes, 2008-11-27, 2008-12-26,
    2009-04-11, MSH vs MSP). Minutes labelled identically by several sources are kept once (`source` = the
    first in the configured order). A minute labelled differently by two rows of the same source is removed too
    (none on the current sources).
  - All labels of the configured sources are kept, including minutes without data (THB 2007-03 → 08):
    training simply finds no 1-min mean for them. The file is the label truth, independent of the data.
  - Built by its own command from the raw sources listed in `stage3.toml`; a sidecar JSON records each
    source's SHA-256, row counts and the conflicting minutes removed (minutes labelled differently by
    two sources). The raw sources are not read again after that.
  - Report: minutes per mission, spacecraft, class and source; conflicts per source pair.

- **Warm start is a real warm start (decided by Bayane, 2026-12-03).** MMS, Cluster and Double Star
  start from the frozen THEMIS model: their trees are added on top of its predictions, so what the
  THEMIS labels taught is kept. v1 did not do this, although it meant to: sklearn's
  `GradientBoostingClassifier.fit` refits the `init` estimator on the new data (`self.init_.fit`), so
  v1's MMS/Cluster/DS models were a THEMIS-settings model retrained on the mission's own labels plus
  250 trees. Implemented with a wrapper whose `fit` does nothing (`science/training.FrozenInit`);
  `stage3.toml` `warm_start = "frozen"` (`"v1"` kept for comparison only).

## 3. Training data (Default, as v1)

- 1-min mean of the cleaned 5 s points present in the minute, with no minimum count, then drop minutes with
  any NaN.
- Label minute *t* (labels rounded to the minute) is matched to the mean over [*t*, *t* + 60 s).
- v1's per-notebook physical thresholds before averaging are **not** applied (stage 2 cleaning replaces
  them; see issue #1).
- Cluster: only minutes whose **every** 5 s point has a CIS mode in {5, 6, 8–14} (§5, §8 P2; v1 kept a minute
  if the 1-min **mean** mode was ≥ 5, which can mix modes and admit 7 or 15).

## 4. Prediction and output (Decided)

- Apply each model to **every 5 s point** (as v1; the model is trained on 1-min means), for region
  selection (stage 4). Stage 6 does not use these 5 s predictions: it applies the same frozen models to
  1-min means, because 5 s classes flicker near boundaries (stage 6 spec §3, 2026-12-02).
- Output per 5 s point: predicted class, **smoothed with a 3-point median filter on the class** (as v1;
  the window never spans a gap > 15 s, segment ends are kept, §8 P4; probabilities are not filtered),
  and the three probabilities `p_msp, p_msh, p_sw`. Region picking and thresholds are left to stage 4,
  so they can change without reclassifying.
- Model per spacecraft (as v1): THEMIS model → THA–THE; Cluster model → C1 and C3; MMS → MMS1; DS →
  DS1.
- Cluster: every point is classified whatever the CIS mode. **The CIS mode is stored next to it** (nearest
  mode sample within ±5 s, else 255 = missing, §8 P3), and
  the mode rules (§5) are applied at stage 4.

## 5. Cluster CIS modes (Decided)

The mode key comes from `cis_mode_key__C1_CP_CIS_MODES`: 0–5 solar wind, 6 RPA (HIA magnetospheric), 7 PROM, 8–10 and 13
magnetospheric, 11, 12 and 14 magnetosheath, 15 calibration.

| Use | Modes kept |
|---|---|
| Solar wind data (stage 4) | 0–5 |
| Magnetosheath / magnetosphere data (stage 4) | 6, 8–14 (reject <= 5, 7, 15) |
| Stage 3 training | 5, 6, 8–14 (v1's `>= 5` minus 7 and 15) |

Evidence (issue #1, comment 7311619510): v1 kept `>= 8` for SW selection. On C1 labelled SW,
2005-01-07 → 14, the HIA/OMNI density median was 0.98 in mode 5 but 0.57 (10–90%: 0.12–0.88) in modes 8/14,
while speed was fine in both. So v1 Cluster SW density is biased low. Modes 0–4 never occur in C1
labelled data (2001–2012).

**Source:** speasy cannot fetch `C?_CP_CIS_MODES`, because CSA lists the dataset without parameters. Download
directly from CSA instead:
`https://csa.esac.esa.int/csa-sl-tap/data?RETRIEVAL_TYPE=product&DATASET_ID=C1_CP_CIS_MODES&START_DATE=<ISO>Z&END_DATE=<ISO>Z&DELIVERY_FORMAT=CDF&DELIVERY_INTERVAL=all`
returns a tgz of CDF. Variables are `time_tags__C1_CP_CIS_MODES` and `cis_mode__C1_CP_CIS_MODES`, with about 5 s cadence.
It matched v1's file (`V210310`) on 99.99% of points on 2005-01-10/11. CDAWeb also carries `cis_mode`
inside `C?_CP_CIS-HIA_HS_{MAG,SW}_IONS_PF`. That copy is not compared yet (CDAWeb was unreachable on 2026-12-01).

## 6. Training report (Decided)

Written after each training, per mission:
1. Held-out test confusion matrix and per-class HSS, next to v1's numbers. For THEMIS, v1 had about 99%
   correct, and the main confusion was MSH ↔ SW.
2. Agreement with v1's served classification, only where a v1 file is configured (§8 P6): the fraction
   of 5 s points in the same region. This is a
   diagnostic only, not a gate.
3. Plots of a few known crossings: time series with the predicted region shaded.

No automatic acceptance threshold. Nicolas reads the report and decides.

## 7. Model lifecycle (Decided)

Models are trained once per release, frozen, versioned and published on Zenodo with the labels. Extending
the end date reuses the frozen models. Retrain only when the labels, the stage 1–2 cleaning or this
recipe change, and produce the §6 report each time.

## 8. Amendments from the implementation plan (Decided, 2026-12-03)

Reviewed in the design session against v1's notebooks on kaa (`Classification_regions/1T_*.ipynb`).

- **P1** v1's block split differs per mission (§2): THEMIS 400 blocks, seed 42; MMS 250, seed 13; Cluster
  (`…_using_status`) 250, seed 42; Double Star 200, seed 42; test 25%, shuffle seed 0 everywhere. Kept as v1.
- **P2** Cluster training minutes: every 5 s point of the minute in modes {5, 6, 8–14}. Replaces v1's
  "1-min mean mode ≥ 5", which admits minutes mixing modes (a mean of 4 and 13 passes) and modes 7 and 15.
- **P3** `cis_mode` of a 5 s point: nearest mode sample within ±5 s, else 255 (missing). Stage 4 treats 255
  as a failed mode rule (`reject = mode`).
- **P4** The class median filter does not span a gap > 15 s (3 bins); segment ends unchanged; probabilities
  unfiltered. Stage 6 applies the same rule at 1 min (gap > 3 min).
- **P5** Stage 3 writes its own month files `classes/sc=/year=/YYYY-MM.parquet`, with the same rows as the
  stage 1+2 month, joined on `time` (no copy of the measurements). Column names fixed: `class` (uint8: 0 MSP,
  1 MSH, 2 SW), `p_msp`, `p_msh`, `p_sw`, `cis_mode` (uint8, Cluster only, null elsewhere).
- **P6** Agreement with v1's classification is reported only where a v1 file is configured.
- **THB labels before 2007-09 (Decided, 2026-12-03): left out, as in v1.** `regions_thb.csv` holds 85,889
  labelled minutes from 2007-03-18 to 2007-08-31 (MSP 44,007, MSH 36,001, SW 5,881). The on-board moments
  used here (`THB_L2_MOM`) start on 2007-08-10, so only 371 of them (one day, 2007-08-26) have moments;
  v1's THEMIS data also started 2007-09-01, and its Table 2 counts match the labels without them. The
  ground ESA moments (`THB_L2_ESA` `peir`, from 2007-03-07) were not adopted: a different product in the
  commissioning phase could bias the THEMIS model all other missions start from.
- **Label inventory (2026-12-03):** the configured files already contain Ambre Ghisalberti's labels
  (`/DATA/ghisalberti/Classification_regions/labels_ambre/C1/C1_region_labels_Ambre.csv` lies 100% inside
  `labels_C1_Gautier_Bayane_and_Ambre.csv`, 99.9% agreement; `…/MMS/MMS1_region_labels_Ambre.csv` 100%
  inside `mms_region_labels_v2.csv`, 100% agreement). Unused THB files (`*_NightSide_*`,
  `regions_night_side_THB.csv`) add little; the `*_bad_proba_event_*` files conflict (30 minutes both MSH
  and MSP) and stay out. The article's Table 2 Cluster count (148,714) matches `regions_c1.csv` alone, not
  the 257,500 minutes of the combined file v1's notebook loads.

## Notes

- v1 provenance gap: the stage 4 notebooks load `mymodel{themis,cluster_from_modes,ds,mms}_1T.pkl`, but
  `Classification_regions/` only holds `.sav` files, and `mymodelcluster_from_modes_1T*` was not found
  under `/home/michotte` or `/DATA/michotte`. It is unknown which Cluster model produced the served data.
