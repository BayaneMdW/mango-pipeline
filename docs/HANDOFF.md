# Handoff: mango-pipeline, 2026-12-01

From Nicolas Aunai (and his Claude on pharemer) to Bayane Michotte de Welle (and her Claude).
This repo rebuilds the MANGO dataset from public archives through speasy. Bayane takes over both
the **implementation** (stages 1+2 plan, tasks left below) and the **design** of stages 5–9.

Read in this order: this file, `CLAUDE.md` (speasy 1.9.1 cheat sheet, checked by real calls), then the
specs in `docs/specs/`.

## 1. Pipeline map and status

v1 = Bayane's notebooks on `kaa` (section 4). The new pipeline follows v1's stages:

| # | Stage | Design | Implementation |
|---|---|---|---|
| 1–2 | Download + per-mission cleaning to 5 s, positions, OMNI L1 | **Done**: `specs/2026-10-22-stage1-2-design.md` | **In progress**: `specs/2026-10-22-stage1-2-plan.md` (section 2) |
| 3 | Region classifiers (retrain) | **Done**: `specs/2026-12-01-stage3-design.md` | not started |
| 4 | Region selection | **Done**: `specs/2026-12-01-stage4-design.md` | not started |
| 5 | Solar wind pairing (OMNI propagated to the spacecraft) | **to design** | – |
| 6a/6b | Boundary crossings / ML boundary models (BS, MP) | **to design** | – |
| 7 | Position normalisation + frames (MSH → SWI, MSP → SM normalised) | **to design** | – |
| 8 | Assembly of the final dataset | **to design** | – |
| 9 | Serving (the `space-mango` server adapts to what this produces) | **to design** | – |

## 2. Stages 1+2 implementation status

Branch `feat/stage1-2`; one commit per plan task. Work was done task by task with a fresh subagent and a
review per task (`superpowers:subagent-driven-development`). Nothing is merged; a draft PR is open.

| Plan task | Status |
|---|---|
| 1 Skeleton + config · 2 Hampel · 3 5 s binning · 4 Temperature · 5 GSE→GSM · 6 Positions · 7 speasy boundary + fixtures · 8 Spacecraft stage | **Done and reviewed** |
| 9 OMNI stage · 10 Command-line tool · 11 First real-data check + PR | **Not started** |

The last test run (at Task 8) gave 143 passed and 44 skipped. All the skipped tests wait for the CDAWeb fixtures:
run `tests/fixtures/record.py --only cda` once CDAWeb is back. Only the C1 and SSC fixtures are recorded.

**Decisions still open** (the implementer's recommendation in brackets):
1. Should a failed month delete the previously built file for that month? [keep that behaviour]
2. Should `release_end`, the spacecraft start/end dates and `fetch_days` be left out of the rebuild check? [yes, otherwise
   every new release rebuilds every month]
3. **Hampel rejects a lot on variable data**: 13% of B and V samples in one C1 hour, with 438 of 720 5 s bins kept.
   [decide at Task 11 with plots] Worth a close look: k = 3, window 5 and the MAD floor were chosen on
   2026-10-22 so that real 1–2-sample excursions are removed, and this rate is probably too high for the magnetosheath.

**Caveats:**
- The CDAWeb units and column names come from master CDFs, not yet from real data. MMS1 B column names may
  carry trailing spaces.
- `n_raw` for T adds the T∥ and T⊥ samples, so "unfiltered / raw" for T reads half its real value.
- speasy disables CSA whenever `HTTP_PROXY` is set, even when empty. `speasy_fetch` refuses to run in that case, and
  the Task 10 CLI start-up check should use the same rule.
- DS1 HIA moments fetched fresh from CSA come back empty (speasy#413). The SciQLop proxy cache still returns
  some DS1 data (e.g. 2005-01-01), which hides the bug: a DS1 build depends on what is cached.
- Minor review notes still open: Ctrl-C does not stop a parallel run quickly; one crashed worker turns the
  remaining months into errors; a few empty-month cases are untested; Hampel has a slow path for many
  3–4-sample pieces.

Answers Nicolas gave the implementer during the run (already applied or to apply):
- Hampel: in segments of at least 5 samples, the 5-point window **slides inward** at the edges, so 1–2-sample
  excursions are removed everywhere. 3–4-sample segments use a shortened window, and segments under 3 samples are not
  filtered. The "unfiltered" count uses a per-sample mask and counts only inside the trimmed month.
- Single-column quantities: the column name is not checked (CSA names it differently from file to file). The count
  and unit are checked, and the returned name is recorded.
- `tests/synthetic.py` may import speasy (the pipeline itself imports speasy only in `fetch.py`).
- GSE→GSM: **exact spacepy conversion as v1**, run **in parallel over months**, with the number of processes as a
  config setting (default 1; kaa about 30). Measured: about 10 min per month per converted vector on one core, and about 140 h
  for the full build serially. v1 also used `Pool(30)`. Interpolating the rotation every 10 min (error about 0.003°)
  was offered and declined.
- CDAWeb was **down on NASA's side on 2026-12-01** (unreachable from LPP, kaa, dedale, dedale-j and outside
  LPP; SPDF/SSCWeb fine). The Task 7 fixtures from CDAWeb (THA, MMS1, OMNI) must be recorded once it is back.
  C1 (CSA) and SSC fixtures can be recorded any time.

## 3. Decisions not written in the specs (global scope)

- **Standalone:** no dependency on `space-mango` (`LaboratoryOfPlasmaPhysics/mango`). Nicolas adapts the server to
  this output. License GPL-3.0-or-later (PR #2, open).
- **Goal:** build the new version, not a bit-for-bit reproduction of v1. Comparison with v1 is a diagnostic only.
  v1 quirks are fixed, not reproduced, and recorded in issue #1.
- **Same physical quantities as v1** (fixed core set: `Bx By Bz Np Vx Vy Vz Tp`, positions). Extras are added
  manually later. There is no plugin or registry machinery.
- **Sources:** CDAWeb where possible. CSA for Cluster HIA moments and all Double Star. **AMDA is down; do not use
  it.** DS1 HIA moments are blocked upstream (SciQLop/speasy#413).
- **No raw store of our own:** speasy and its cache are the raw layer. Cleaned data are built by chunks, and
  upstream changes are detected by our own checksums.
- **Frames:** use archive GSM when available, else spacepy GSE→GSM as v1.
- **Release end date fixed in config**; the first release ends 2026-06-30. Models are frozen per release (stage 3 §7).
- **Machine-agnostic** (output root from config). `kaa` is the reference machine for full builds; development
  happened on pharemer. Mind memory: one heavy build or test at a time.
- **Distribution:** outputs, hand labels and frozen models go to the existing **Zenodo** record (new version);
  server data go to hephaistos. Permission from G. Nguyen and Bayane to publish labels and v1 models is still to be
  confirmed.
- **No instrument quality flags** (non-Q THEMIS B everywhere; flag study in issue #1, dropped).

## 4. Where v1 lives (kaa, read-only)

- Notebooks: `/home/michotte/These/` (not under git).
  - Stage 1–2: `Datasets/{THEMIS,Cluster,MMS,Doublestar,OMNI}/`; THEMIS Nov 2024 rebuild in
    `/DATA/michotte/Datasets/Missions/THEMIS/`.
  - Stage 3: `Classification_regions/` (labels in `label_region/`).
  - Stage 4–5: `Datasets/Preprocessing/Region_selection/` (the MSP notebook exists only as `…-Copy1`).
  - Stage 6: `BS_MP_models/boundaries_models_with_ML/`.
  - Stage 7: `Datasets/Preprocessing/Changement_coord/` (`MSH_GSM_to_SWI.ipynb`,
    `MSP_GSM_to_SM_normalised.ipynb`; the latter is the right one for MSP, not the generic SM notebook).
  - Helpers: `Python_function/My_functions/` (e.g. `preprocessing_data.py`); notebooks use `spok`.
- Data: `/DATA/michotte/Old_Datasets/Datasets_These/{Mission}/` (the notebooks still point to the old
  `/DATA/michotte/Datasets/...` paths).
- v1 provenance gaps found: two different `MP_GBR_V1.pkl` (75 MB in `boundaries_models_with_ML/`, 46 MB in its
  `test/`); stage 4 notebooks load `mymodel*_1T.pkl` models that do not exist (`.sav` only), and SW used
  Ambre Ghisalberti's C1/MMS models; v1 MMS1 positions came from `/DATA/nguyen/MMS/MMS1_pos.pkl`.
- Stage 5 starting point (v1): `OMNI_Safrankova(...)` in the Region_selection notebooks. It shifts OMNI by
  (BS_x0 − X_sat)·R_E / |Vx|, with Vx a ±2 min rolling mean and BS_x0 from OMNI (fill 13.45). An unshifted
  `omni_current` is also kept.

## 5. Open items

1. Record the CDAWeb fixtures when CDAWeb is back (section 2).
2. Finish the stage 1+2 plan, then the first real-data check and PR (plan Task 11).
3. Design stages 5–9. Then write plans for stages 3–9.
4. Cluster CIS modes: fetched by direct CSA download (stage 3 spec §5). The CDAWeb copy (`cis_mode` inside
   `C?_CP_CIS-HIA_HS_{MAG,SW}_IONS_PF`) is not compared yet.
5. First-run checks listed in the specs: stage 3 training report; stage 4 count of MSH points > 10 R_E beyond the
   model bow shock.
6. Zenodo permission (labels, models). PR #2 merge (license).
7. `C?` temperature units from CSA are unverified end to end (stage 1–2 spec).

## 6. How the design was done (worked well)

- Stage by stage through v1. For each stage, read v1's notebooks on kaa first, then ask one question per
  message with a recommendation. Record the decision, and write a spec in `docs/specs/` once the stage summary is
  explicitly approved.
- Check claims about v1 against the notebooks, not memory. "As in v1" was ambiguous more than once (e.g. THEMIS
  2022 vs 2024 versions, Cluster mode filter ≥ 5 vs ≥ 8).
- Results of checks and v1 findings go to issue #1 as comments: Q vs non-Q, quality flags, Cluster CIS modes
  (comment 7311619510).
