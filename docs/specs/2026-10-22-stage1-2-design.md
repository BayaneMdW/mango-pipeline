# Stages 1+2 design: spacecraft data → 5 s

Status: validated, 2026-10-22; implementation decisions 2026-12-01 in §9. Implementation plan: `docs/specs/2026-10-22-stage1-2-plan.md`. Source: design session with Nicolas Aunai, 2026-10-22.
Sections marked **Decided** were agreed with Nicolas. **Proposal** and **To confirm** are not.

## 1. Scope

- **In:** stages 1+2 for THA, THB, THC, THD, THE, C1, C3, MMS1, DS1: fetch instrument data and
  positions through speasy, clean at native resolution, average to 5 s, write Parquet.
- **Also in:** OMNI L1, 1-min (§8).
- **Out:** region selection,
  pairing, normalisation, ARTEMIS cut of THB/THC, Cluster CIS modes, Zenodo.
- **Not a goal:** bit-for-bit reproduction of v1 (B. Michotte de Welle's notebooks on `kaa`,
  `/home/michotte/These/Datasets/*/`). v1 quirks are fixed, not reproduced; changes go in issue #1.
- The package is standalone (no dependency on `space-mango`) and machine-agnostic (one env var or
  config entry for the output root). `kaa` is the full-build machine; development is on pharemer.

## 2. Spacecraft, spans, products (Decided, ids checked)

All through speasy 1.9.1 with `SPEASY_CORE_DISABLED_PROVIDERS=amda`. Ids, units and fill values
were checked against the speasy inventory and by real calls on 2026-10-22.

Span: from the v1 start to the **release end** (config; first release 2026-06-30) or the end of the
products, whichever comes first.

| sc | v1 start | end | B | moments (Np, V, T) | position |
|---|---|---|---|---|---|
| THA–THE | **2007-09-01** (as B. Michotte de Welle's Nov 2024 rebuild; problem with the first months recalled, cause undocumented) | release end; THE B ends 2026-02-23 | `cda/TH?_L2_FGM/th?_fgs_gsm` (GSM, non-Q, Q2) | `cda/TH?_L2_MOM/th?_peim_density`, `…_peim_velocity_gsm` (GSM), `…_peim_t3_mag` (eV, 3 diagonal terms in field-aligned coordinates; their mean is the trace/3) | `ssc/themisa..e` |
| MMS1 | 2015-09-01 | release end | `cda/MMS1_FGM_SRVY_L2/mms1_fgm_b_gsm_srvy_l2` (GSM; 4 columns, `Bt` dropped) | `cda/MMS1_FPI_FAST_L2_DIS-MOMS/mms1_dis_numberdensity_fast`, `…_bulkv_gse_fast` (GSE), `…_temppara_fast`, `…_tempperp_fast` (eV) | `ssc/mms1` |
| C1 | 2001-01-11 | HIA ends 2020-06-17 | `C1_CP_FGM_SPIN/B_vec_xyz_gse__C1_CP_FGM_SPIN` (GSE), on both CDA and CSA — see Q3 | `csa/C1_CP_CIS-HIA_ONBOARD_MOMENTS/{density,velocity_gse,temp_par,temp_perp}__C1_CP_CIS-HIA_ONBOARD_MOMENTS` (cm⁻³, km/s GSE, **MK**) | `ssc/cluster1` |
| C3 | 2001-01-11 | HIA ends 2009-11-12 | as C1 | as C1 with `C3_` | `ssc/cluster3` |
| DS1 | 2004-02-04 | HIA ends 2007-10-15 | `csa/D1_CP_FGM_SPIN/B_vec_xyz_gse__D1_CP_FGM_SPIN` (GSE) | `csa/D1_CP_HIA_ONBOARD_MOMENTS/{density,velocity_gse,temp_par,temp_perp}__D1_CP_HIA_ONBOARD_MOMENTS` (MK) — **not retrievable, see Q1** | `ssc/doublestar1` |

v1 sources for reference: THEMIS from CDAWeb (`fgs_gsmQ`, `peim_*`), positions `TH?_OR_SSC/XYZ_GSM`;
Cluster, DS and MMS moments/B from AMDA; MMS positions from SSC. The Nov 2024 rebuild
(`kaa:/DATA/michotte/Datasets/Missions/THEMIS/`) used non-Q `fgs_gsm` and `peim_*`, from 2007-09-01.

## 3. Native-resolution cleaning (Decided)

Per product, before any averaging:

1. Select the quantity's columns (names checked for multi-column products; single-column products:
   count checked, label recorded — §9 D4), then
   `sanitized(drop_fill_values=True, drop_nan_and_inf=True, drop_out_of_range_values=False)`: a
   sample with any bad component is dropped. Duplicate timestamps: first kept, counted. Units are
   checked against the archive's verbatim unit string. No physical thresholds, no quality flags (issue #1).
   CSA VALIDMIN/VALIDMAX are never used.
2. **3-point median filter** on each component alone (§9 D6, replaces the Hampel filter): every
   sample becomes the median of itself and its two neighbours. No sample is removed; a 1-sample
   excursion is replaced by a neighbour's value, a 2-sample one is kept. The window never spans a
   data gap: each continuous segment is filtered alone (gap = dt > 3 × cadence, Q5); the first and
   last samples of a segment are kept unchanged; segments of < 3 samples are not filtered and are
   counted per sample (`n_unfiltered`, §9 D2). Chunks are fetched with a 600 s overlap so the
   result does not depend on chunk boundaries.
3. Quantity groups: **B** (3), **Np** (1), **V** (3), **T** (T∥, T⊥; THEMIS: 3 field-aligned
   diagonal terms).
4. The filter runs across a sampling-rate change inside a segment (e.g. MMS FGM 8 → 16 Hz: dt only
   shrinks, no break); the observed median dt per product is recorded in provenance.

## 4. 5 s means and derived quantities (Decided)

- Fixed UTC grid of 5 s bins `[t, t + 5 s)`, `t` a multiple of 5 s since the epoch; each bin is
  **labelled at its centre** `t + 2.5 s`. Mean of the valid native samples of each group.
- Per bin: number of native samples used, `n_B` for B and `n_mom` for the moments. Np, V and
  T come from one moment measurement and are joined on time before the median filter: a moment
  sample is used only if all three are valid (§9 D7). The `flag_*` columns were dropped with the
  Hampel filter (§9 D6).
- A bin is **dropped if any core group is empty** or if it has no position.
- **Tp** = (T∥ + 2 T⊥)/3 (THEMIS: mean of the 3 field-aligned diagonal terms), in K from the declared units:
  eV × 1.160451812e4 (THEMIS, MMS), MK × 1e6 (CSA). v1 multiplied CSA-origin values by 1.16e4
  because AMDA served them in eV; the new factor follows the CSA units.
- **Frames:** GSM from the archive when available (THEMIS B and V, MMS B). Otherwise GSE→GSM with
  spacepy as v1 did (`Coords(v, 'GSE', 'car')`, `.ticks = Ticktock(times, 'ISO')`,
  `.convert('GSM', 'car')`), applied to the 5 s means as in v1 (MMS V, Cluster/DS B and V).
  Exact, no approximation; it costs ~1.15 ms per row, so months run in parallel (§9 D3).

## 5. Positions (Decided)

- SSCWeb GSM in km (~1 min), **PCHIP** onto the bin centres, no extrapolation, no interpolation
  across SSC gaps > 5 min.
- km → R_E with **R_E = 6378.16 km** (Q4). X, Y, Z in R_E;
  R = √(X²+Y²+Z²), θ = arccos(clip(X/R, −1, 1)), φ = arctan2(Y, Z) (NaN if R = 0), in radians, as v1's
  `space.coordinates.cartesian_to_spherical` (θ from +X, φ around X).

## 6. Output and provenance (Decided)

- ~~No raw store: speasy and its cache are the raw layer.~~ **Amended 2026-12-16: raw archive, §11.**
  Fetch per month (≤ 1 month), process, write
  Parquet partitioned by (spacecraft, year): `<root>/spacecraft/sc=THA/year=2015/2015-03.parquet`.
- Columns: `time` (bin centre, UTC), `Bx By Bz Np Vx Vy Vz Tp X Y Z R theta phi`, `n_B`, `n_mom`.
- One provenance JSON per chunk: a `DATA_VERSION` bumped on behaviour changes, package and library
  versions (speasy, numpy, scipy, spacepy gate the rebuild; package and polars are recorded only), the effective product config, pipeline
  parameters, CSA `product_last_update`, per-group counts (raw, sanitized out, duplicates,
  unfiltered, unjoined) and **our checksum of the fetched values** (detects upstream changes on
  re-runs, once speasy's cache revalidates). CDA FILE CDF versions are deferred. A chunk is rebuilt
  unless its output exists with matching provenance. Writes are atomic; a failing month is recorded
  and the run continues. **A failure never deletes a good month** (rule (a), decided 2026-12-13): see
  the incident note below.

## 7. Foundations (validated by Nicolas, 2026-10-22)

- Python ≥ 3.11, `uv` project, `src/mango_pipeline/`, polars + pyarrow, numpy/scipy,
  speasy ≥ 1.9.1, < 1.10, spacepy ≥ 0.7, < 0.8 (exact versions in `uv.lock`; an upgrade is a
  `DATA_VERSION` bump). pytest, ruff, basedpyright, same settings as `../mango`.
  License GPL-3.0-or-later (PR #2).
- `science/`: pure functions, no I/O (median filter, binning, temperature, frames, interpolation).
  `stages/spacecraft.py`: fetch → science → write. `config/`: `pipeline.toml` (all numeric
  parameters), `products.toml` (spacecraft and OMNI → product ids, verbatim units, column names,
  frame, cadence), both in `src/mango_pipeline/data/`. `science/` also holds `positions.py` and `omni.py`;
  `stages/omni.py` runs OMNI.
- No content-hash store or runner: provenance check per chunk only.
- Large products are fetched in sub-chunks (`fetch_days` per product, e.g. 1 day for MMS FGM) with an
  overlap margin; each sub-chunk is cleaned and binned before the next, so memory stays bounded.
- Samples in segments too short for the median window are counted (`n_unfiltered`) in provenance,
  so a cadence change that defeats the filter is visible.
- CLI with cyclopts (as `../mango`): `mango-pipeline spacecraft --sc THA --year 2015`.
- Tests: synthetic unit tests (Hampel: clean step, 2-point transition, 1/2/3-sample excursions,
  quantized data, gaps, chunk overlap; binning and centre labels; PCHIP gap rule; Tp units; frames);
  a small recorded fixture per mission in the repo so tests run offline; network tests marked and
  skipped by default.

## Questions raised with Nicolas (all answered 2026-10-22)

- **Q1 — DS1 moments are not retrievable through speasy.** `D1_CP_HIA_ONBOARD_MOMENTS` returns
  `None` for every week tried (2004–2007). Cause: speasy asks CSA for `CDF_ISTP`, and CSA returns an
  empty archive for this dataset; the same request in `CDF` or `CEF` returns the data (checked with
  curl, 2005-03-01). D1 FGM works. **Answer: fix upstream in speasy** (https://github.com/SciQLop/speasy/issues/413). DS1 is configured as
  above and produces data once speasy can fetch it.
- **Q2 — THEMIS B.** v1 (2022) used `th?_fgs_gsmQ` (CDAWeb `FUNCT: apply_fgm_qflag`), the Nov 2024
  rebuild non-Q `th?_fgs_gsm`. **Decided: `th?_fgs_gsm`; no quality flags and no Q variants for any
  mission** (per-mission flag study done and dropped; recorded in issue #1).
- **Q3 — Cluster FGM: CDA or CSA.** Same product on both. Proposal: CSA (source archive, one
  provider and one provenance mechanism for all Cluster data). **Accepted.**
- **Q4 — R_E.** v1 used astropy `R_earth` = 6378.1 km for MMS; THEMIS positions came in R_E from
  `TH?_OR_SSC`, whose ratio to SSCWeb km is 6378.16 km (checked). Cluster/DS came from AMDA
  (UNVERIFIED). **Accepted: 6378.16 km.**
- **Q5 — Parameters:** Hampel MAD floor per quantity ("resolution"; proposal B 0.1 nT,
  Np 0.01 cm⁻³, V 1 km/s, T 1e4 K) and the gap threshold per product for the Hampel segments
  (proposal: 3 × the product's nominal cadence). **Accepted.**

## 8. OMNI L1 (Decided, validated by Nicolas 2026-10-22)

Separate stage, 1-min, from **`cda/OMNI_HRO2_1MIN`** (not HRO as in v1; agreed with B. Michotte de
Welle). Variables (ids, units and fills checked in the inventory): `BX_GSE` (nT, fill 9999.99),
`BY_GSM`, `BZ_GSM`, `proton_density` (n/cc, 999.99), `Vx Vy Vz` (km/s GSE, 99999.9), `T` (K, 9999999),
`Pressure` (nPa, 99.99), `Beta` (999.99), `Mach_num` (999.9), `BSN_x` (Re, 9999.99).
Span: 2000-01-01 (v1 start) to the release end; HRO2 covers 1995-01-01 to 2026-07-08.

| | v1 | new |
|---|---|---|
| product | `OMNI_HRO_1MIN` | `OMNI_HRO2_1MIN`, same 12 variables |
| fills | `df[df >= df.max() - 10] = NaN` | `sanitized()` per variable |
| filter | none | **none** (§9 D6: OMNI is already a cleaned product; the Hampel filter planned here was dropped). B and V: the 3 variables are inner-joined on time after sanitize, a minute missing any component is missing for the whole vector |
| gaps | `interpolate('nearest', limit=5)` (pandas: fills the first 5 missing minutes of every gap, from the left) | every missing minute ≤ 5 min from a valid minute is filled from the nearest one (ties → earlier): gaps ≤ 10 min filled entirely, longer gaps 5 min at each edge (Q6); per-row `filled` flag; B and V filled as vectors. **OMNI only: spacecraft data are never gap-filled.** |
| order | — | sanitized → gap fill → drop a minute still missing any variable |
| V frame | GSE→GSM spacepy | same; B taken as GSM directly (`BX_GSE` = Bx GSM) |
| cone angle | `arctan(√(By²+Bz²)/Bx)` (±90°, discontinuous at Bx = 0) | `arctan2(√(By²+Bz²), Bx)` ∈ [0°, 180°]; clock `arctan2(By, Bz)` unchanged |
| storage | 1 min + 5 s nearest copy | **1 min only**, `<root>/omni/year=YYYY/YYYY-MM.parquet` + provenance |
| Dst | from AMDA | dropped |
| BSN_x | `x_bs[x_bs.X > 30] = NaN` | no threshold (same rule as everywhere) |

Output columns: `time`, `Bx By Bz Np Vx Vy Vz T Pressure Beta Mach_num BSN_x` (GSM for B, V),
`cone clock` (degrees), `filled`. The time label is kept as OMNI gives it: the **start** of the
averaged minute ("The 1-min time tags are at the start (not midpoint) of the data used in the
average"), and it is the arrival time at the bow shock nose, not the observation time ("Time tags in
records of all these products are target-arrival times"),
[OMNI HRO documentation](https://omniweb.gsfc.nasa.gov/html/HROdocum.html) §4 and §1, read
2026-12-02. Pairing (stage 5) must account for both. Recorded as `time_tag` in each month's provenance.
`filled` is True when any group of the minute was filled. Provenance per group adds `n_missing`
(minutes of the month with no valid group row before the fill) and `n_filled`.

- **Q6 — decided (a)**, see table. **Q7 — decided**: OMNI-only MAD floors Pressure 0.01 nPa,
  Beta 0.01, Mach_num 0.1, BSN_x 0.01 R_E; B, Np, V, T as spacecraft.

## 9. Decisions during implementation (Nicolas, 2026-12-01)

Taken while executing the plan (Tasks 1–10 done; 11 in progress, 2026-12-02). They override earlier text.

- **D1 — Hampel edges: sliding window** (superseded by D6: the Hampel filter is gone). The clipped 3–4-sample edge window gave wrong results
  (segment start `0, 50, 50, 0, 0…`: the good sample 0 flagged, the first 50 kept; `50, 50, 0, 0…`
  kept entirely). Segments of ≥ 2h+1 samples now use a full window shifted inward at the edges;
  3..2h samples keep the clipped window; < 3 are not filtered. Cost: a genuine level change in the
  2 samples next to a gap is flagged, as it already is inside a segment.
- **D2 — `unfiltered` per sample** (kept for the median filter). `hampel()` returned a per-sample bool mask instead of a count,
  so `n_unfiltered` is counted after trimming the overlap (a single number per fetched piece made
  it depend on chunking).
- **D3 — GSE→GSM exact, months in parallel.** spacepy as v1, no interpolated rotation; months run
  in parallel, `processes` in `pipeline.toml` (default 1; ~30 on kaa). `processes`, like
  `output_root`, does not gate the rebuild.
- **D4 — Single-column labels not checked.** CSA labels single-column products differently from
  file to file (C1 HIA density: `density__C1_CP_CIS-HIA_ONBOARD_MOMENTS` in 2001-03 and for C3 in
  2005-01, `Ion density` for C1 in 2005-01; speasy 1.9.1 `csa/__init__.py:167-196`). For
  single-column products the loader checks there is exactly one column, keeps the unit check, and
  records the label returned in provenance. Multi-column products keep the exact name check.
  CSA FGM columns are `Bx, By, Bz` (real call), CSA moments V `x, y, z`.
- **D5 — `tests/synthetic.py` may import speasy** (it builds SpeasyVariable objects); production
  code imports speasy only in `fetch.py`.
- **D6 — 3-point median filter instead of Hampel (decided 2026-12-02).** The first
  real-data run (Task 11, kaa) showed the Hampel filter (window 5, k = 3) removing ordinary
  fluctuations, not spikes: THA 2015, every month, 9.5–12 % of V and 12.5–15 % of T samples
  (B 0.8–3.4 %, Np 2–4 %); MMS1 2017-01, V 10.9 %. On a turbulent magnetosheath hour
  (THA 2015-03-17 17–18 UTC) it removed 16 % of B, V and T samples scattered through the signal.
  Replaced by a 3-point median on each component before the 5 s means: nothing is removed, a
  1-sample excursion takes a neighbour's value, a 2-sample one survives. Same gap rule (no window
  across dt > 3 × cadence), segment edges unchanged, segments < 3 samples unfiltered (counted).
  OMNI is not filtered at all. The `flag_*` columns, `n_flagged` counts, Hampel parameters and MAD
  floors (Q5, Q7) are removed. `DATA_VERSION` 2.
- **CSA and `HTTP_PROXY` (fact, checked):** speasy 1.9.1 disables CSA whenever `HTTP_PROXY` is
  present, even empty (`csa/__init__.py:157`, `is not None`). `speasy_fetch` raises for `csa/`
  products whenever the variable exists.
- **Checksum encoding:** rows hashed as one structured array (int64 ns time, float64 values) in
  time order, after a header `(product id, t0, t1, "<f8", ncomp)`; positions are checksummed too.
- **T raw count:** `n_raw` for T adds the T∥ and T⊥ samples (plan convention), so
  `n_unfiltered / n_raw` for T reads half the per-row ratio.
- **D7 — Joint moments, one count `n_mom` (decided 2026-12-02).** `n_Np`, `n_V` and `n_T` were
  checked with the median filter on real months: equal on every row of MMS1 2017-01 (305,761 rows)
  and of THA 2015-03 except 2 of 527,471 rows, where THA T has extra fill values (4,108 T samples
  sanitized out against 203 for Np and V); equal on the C1, THA and MMS1 fixtures. Np, V and T
  are therefore processed as one unit: cleaned per product, joined on time (a sample is used only
  where all three are valid), median-filtered on the joined series, binned together. One column
  `n_mom` replaces `n_Np n_V n_T`; provenance keeps per-group counts and adds `n_unjoined`
  (clean samples dropped because another moment quantity was not valid). B stays alone (`n_B`).
  `DATA_VERSION` 3. **Join tolerance (2026-12-03):** the first THA 2015 run lost all of
  2015-01-01 (29,653 samples) and most of September: the archive stamps THA velocity about 100 ns
  off density and temperature on some days, so an exact time join dropped them. Samples now join
  to the nearest density time within `join_tolerance_s` = 1 ms (`pipeline.toml`), far below the
  3–4.5 s moment cadences; the joined row takes the density time stamp. `DATA_VERSION` 4.

**Still open (asked, not answered):** (a) *decided 2026-12-13, see below*; (b) leave `release_end`, spacecraft start/end and `fetch_days`
out of the rebuild key (recommended; as is, the next release rebuilds every month). (c) The Hampel
rejection rate: answered by D6.

**Incident (2026-12-13): every non-Cluster stage 1+2 month on kaa deleted.** CDAWeb stopped answering
kaa (~13:00; most likely LPP's address blocked after 36 direct processes drew HTTP 429). `_run_month`
fetches before its freshness check (change detection on fetched values), so on an already-built month a
fetch failure took the error branch, `write_atomic(None, error provenance)`, which deletes the good
Parquet (rule (a)). Three retry passes emptied THA, THB, THC, THD, THE, MMS1 and DS1; C1 (not rerun)
kept its 18 months. Later stages (classes, selection, pairing, crossings, models) are intact; the data is
public and rebuildable. Rule (a) to be decided again (open).
Audit of the error paths (implementation tab, same day): only stage 1+2 (`spacecraft.py:524`) and OMNI
(`omni.py:302`) delete output on a failed build, and both fetch before the freshness check, so OMNI is
exposed the same way (not rerun since). Classify, select, pair, crossings and import-v1-crossings write
nothing on error. With stage 1+2 missing, their outputs are kept but orphaned (provenance names inputs
that no longer exist). Hazard: stage 3 `train --mission` must not run until the label months are rebuilt.
**Rule (a), decided by Bayane (2026-12-13), implemented in `82a5a3a`** (spacecraft and OMNI alike,
`provenance.record_failure`):
- A failed build of a month that has a successful build (JSON without error, Parquet present when
  n_rows > 0) leaves its Parquet and JSON untouched; the failure provenance goes to
  `YYYY-MM.error.json`; the run reports "error … (previous build kept)".
- A month never built gets the error JSON and no Parquet, as before.
- `YYYY-MM.error.json` is removed when the month next builds or is found current (skipped).
- Rebuild after the incident: through the LPP proxy, at most 12 processes, when Bayane says so.
- **DS1 is not rebuilt** (Bayane, 2026-12-14: "do not download DS1, use the data I have"). Its stage 1+2
  months lost in the incident stay missing; DS1 crossings come from our earlier run and v1's lists
  (stage 6 spec §13). Consequence, open: the later DS1 stages (4–8) have no 5 s input.

**Data caveats:** CDAWeb was down (NASA side) on 2026-12-01; the fixtures were recorded on
2026-12-02. The real data confirmed every THA and OMNI unit and column string, except MMS1 FGM:
its unit is `nT`, not the master CDF's `nT (all flags)` (fixed). The recorded MMS1 window is 16 Hz
fast survey.
DS1 HIA: a fresh CSA request returns nothing (speasy#413), but the SciQLop cache returns data for
2005-01-01 (881 samples), which masks the bug.

## 10. Task 11 validation on real data (2026-12-03, kaa, commit e0d7913, DATA_VERSION 4)

Built with the CLI on kaa (`~/MANGO_pipeline`), compared with the v1 datasets (read only).

| Data | Rows | v1 rows | Parquet |
|---|---|---|---|
| THA 2015, 12 months | 6,193,565 (92–99.6% of 5 s bins per month) | 6,193,567 (Nov 2024 rebuild, `THA_data_20070901_20241117.pkl`) | 591 MB |
| MMS1 2017-01 | 305,761 (57.1%: fast survey only) | 305,761 (rows without NaN, `MMS1_data_GSM_5S_2015_2021.pkl`) | 28 MB |
| OMNI 2015, 1 min | 468,822 (80–97% of minutes) | 461,825 (rows without NaN, `OMNI_data_1T_2000_2021.pkl`) | 26 MB |

- THA equals the 2024 rebuild month by month in 10 of 12 months; March and June are one row short.
  MMS1 equals v1. OMNI has 1.5% more rows than v1 from the nearest-minute fill (§8).
- Cleaning losses are small: B sanitized out < 0.01%, moments 0.01–0.45% per month; 0–46
  duplicate times per month; segments too short for the median filter < 0.03%.
- Size: about 95 bytes per 5 s row, so about 600 MB per spacecraft-year at full coverage.
- Time: OMNI one year 7 min with 12 processes (74 min sequential); a THA month takes minutes
  when fetched, seconds from the speasy cache.
- Plots (one THA day, one MMS1 day, one THA magnetopause crossing with native samples, median
  filter and 5 s means) in `~/MANGO_pipeline/analysis/` on kaa: continuous, the filter removes
  isolated spikes (e.g. one 1,000 cm⁻³ density sample) and keeps the boundary jumps.
- Found and fixed during the run: the exact moment join (D7, join tolerance).

## 11. Amendment: raw archive (2026-12-16)

**Decided (Bayane, 2026-12-16):** the raw spacecraft measurements are saved as files, one folder per
mission, under `kaa:/DATA/michotte/Datasets/Missions` (created 2026-12-16, empty; same filesystem as
`/home`, 65 T, 95% used, 3.9 T free). Replaces "speasy and its cache are the raw layer" (§6).

Why: CDAWeb blocks or goes down (incident of 2026-12-13); each stage 1+2 setting change re-fetches
everything; the speasy cache on kaa is full (18 of 20 GB) and evicts; THEMIS CDA-API fragments expire
after 7 days.

**Defaults 1, 3–9 confirmed by Bayane (2026-12-16); 2 and 10 changed by her (below).**

1. **What is stored:** speasy's output exactly as returned by `get_data`, before any cleaning: time,
   values in their delivered dtype, and the variable's meta. Not the original CDFs (THEMIS GSM is a
   CDAWeb virtual variable, and speasy has no frame transforms). Positions (`ssc/…`) and OMNI too.
2. **Layout (Bayane): one flat folder per spacecraft**, product and month in the file name, no year
   folder: `Missions/<mission>/<sc>/<provider>__<dataset>__<variable>__<YYYY>_<MM>.parquet`, and the
   JSON with the same stem (`…__<YYYY>_<MM>.json`). Missions `THEMIS`, `MMS`, `Cluster`, `DoubleStar`,
   `OMNI` (OMNI: `<sc>` = `omni`). The provider stays in the name (C1 FGM exists on both CDA and CSA).
   Example: `Missions/THEMIS/tha/cda__THA_L2_FGM__tha_fgs_gsm__2010_03.parquet`.
3. **Format:** Parquet (zstd), `time` as int64 ns UTC plus one column per component named as in
   `.columns`; readable without speasy and independent of its version. Not speasy's own cache format
   (pickled variables tied to the speasy version).
4. **Sidecar JSON:** the full speasy meta, unit, columns, product id, speasy version, fetch time (UTC),
   CSA `date_last_update`, CDA FILE CDF versions when available, row count, and **our checksum of the
   values** (the same function as the stage 1+2 currency key). A month with no data gets a JSON with
   `n_rows = 0`, so "fetched, empty" differs from "not fetched".
5. **Months:** exact calendar months [start, next month); stage 1+2 reads the edges of the neighbouring
   months for its 600 s overlap.
6. **Reading:** stage 1+2 reads the archive and fetches nothing. The checksum stays the currency key.
7. **Download:** a separate command `fetch-raw`, at most 12 processes, through the LPP proxy; it
   fetches only months absent from the archive. It starts with **one test request through the proxy**
   and reports whether it answers (on 2026-12-13 the proxy and its CDAWeb mirror hung on data requests
   from kaa). If it hangs, the run stops and Bayane chooses: wait for the proxy, or go direct with few
   processes. It refuses to start if the free space
   is below twice its size estimate. One real month is measured first (estimate 60–100 GB in all, mostly
   MMS FGM srvy).
8. **Upstream changes:** checked only by an explicit `refresh` command (once per release): CDA FILE
   products compare CDF versions, others re-fetch and compare checksums. A changed month is replaced
   atomically; its JSON keeps the previous checksum and date.
9. **Safety (as rule (a)):** a failed fetch never deletes or alters an archived month; writes are atomic.
**Implementation (`136bc92`, 2026-12-16, 384 tests) and its deviations from the defaults above:**
- Stage 1+2 and OMNI read the archive by default; a missing month inside the needed span raises
  `NotArchived`, so the month fails and an existing build is kept (rule (a)). Overlap beyond the mission
  span counts as empty.
- `fetch-raw`: test request (first hour, 120 s timeout), one measured month per product, free space ≥ 2×
  estimate, ≤ 12 processes, `--direct` flag; refuses `SPEASY_PROXY_ENABLED=false` without `--direct`,
  and AMDA products. The `HTTP_PROXY` check for C1/C3 moved here from the spacecraft command.
- Deviation (8): **`refresh` re-fetches and compares checksums for every product**, CDA FILE included;
  CDF versions are neither compared nor recorded (speasy's cache API lists the whole cache, not a month).
- `archive_root` = `/DATA/michotte/Datasets/Missions` in `pipeline.toml`, env `MANGO_ARCHIVE_ROOT`;
  not part of the currency key.
- `fetch-raw --year` also archives one month on each side, and the archived span is widened by the
  overlap (600 s spacecraft, 3,600 s OMNI): e.g. OMNI 1999-12 is archived.
- Optional product bounds (`min_excl`, `max_incl`, `max_norm`), left out of the provenance when unset,
  so no other currency key changes.

10. **Missing sources:** Cluster waits for CSA. **DS1 (Bayane, 2026-12-16): "use my local DS1 data"**,
    see §12.

## 12. Amendment: DS1 from local AMDA files (2026-12-16)

Source (read on kaa 2026-12-16, read-only): `/DATA/michotte/Old_Datasets/Datasets_These/DoubleStar/raw/`,
pandas pickles of July 2021 written by `These/Datasets/Doublestar/download_doublestar.ipynb` with
`spwc.get_data("amda/<product>")` (speasy's predecessor), products `ds1_n ds1_v_gsm ds1_t ds1_b_gsm
ds1_xyz_gsm`.

| file | rows | cadence | span | content |
|---|---|---|---|---|
| `ds1_b_gsm` | 23.5 M | 3.8 s | 2004-02-04 → 2007-08-21 | 3 comp GSM (nT); 114 k NaN; up to ~37,000 nT near perigee |
| `ds1_n` | 20.6 M | 4.1 s | 2004-02-04 → 2007-08-28 | cm⁻³; 781 k NaN; negative values and spikes to 8e5 |
| `ds1_v_gsm` | 20.6 M | 4.1 s | as n | 3 comp GSM (km/s); garbage values to ±1e29 |
| `ds1_t` | 20.6 M | 4.1 s | as n | 2 comp; fill −8.62069e32 (1.06 M rows, both comp) = CSA's −1e31 MK × 86.17 eV/MK, so **eV**; medians 1,033 and 1,297 |
| `ds1_xyz_gsm` | 1.87 M | 60 s | 2004-02-04 → 2007-08-28 | **R_E** (|X| ≤ 13.4), R_E value of AMDA unknown |

The moment files share one time index: not sorted, 5,271 duplicate times; B has 37.

**Decided (Bayane, 2026-12-16)**; these are the files she meant.
- (a) Archived as `Missions/DoubleStar/ds1/amda__<param>__<YYYY>_<MM>.parquet` + JSON, split by month
  from the pickles; the JSON records the pickle path and its SHA-256, `source = "local amda pickle"`.
  **The archive keeps the raw values** as in the pickles.
- (b) DS1's stage 1 products are these GSM products, used as they are: no GSE→GSM step for DS1.
- (c) **Positions stay in R_E as delivered** (unit `"R_E"` in the JSON); no km conversion, no SSCWeb
  check. Stage 1 reads the unit and skips the division by R_E when the position is already in R_E
  (`interpolate_positions` takes km today). Note: AMDA's R_E constant is not documented; a different
  value (e.g. 6371.2 km) would shift positions by ≤ 0.1% (≤ 0.015 R_E at DS1's apogee).
- (d) **Temperature: components are [T∥, T⊥]** (Bayane), Tp = (T∥ + 2T⊥)/3, eV → K. No check against v1.
- (e) Stage 1 cleaning for DS1: the AMDA fill (−8.62069e32) → NaN; bounds Np (0, 1e3] cm⁻³,
  |V| ≤ 3,000 km/s, T > 0; sorted by time; at a duplicate time the first value is kept (counted).
- (f) One-off command `import-local-ds1`, not `fetch-raw`; never refreshed.
- **Afterwards:** compare the AMDA-built DS1 months with the CSA-built ones (stage 3 classes, stage 6
  crossing inputs); Bayane then decides whether to retrain the DS model (`20261207-812dd276`).

**Run (kaa, local only, 2026-12-16):** `import-local-ds1` wrote 5 products × 45 months (215 with data,
10 empty), 1.0 GB, 67 s. DS1 stage 1+2 from the archive: 43 months built; 2007-09 and 2007-10 empty
(the AMDA data end 2007-08-28; CSA HIA ran to 2007-10-15).

**AMDA vs CSA** (1-min means of our 5 s rows vs the DS model's training table, 113,037 of 113,653
labelled minutes matched; median, p5 / p95):

| quantity | median | p5 / p95 |
|---|---|---|
| Np, relative | 0.000 | −0.025 / +0.026 |
| Tp, relative | 0.000 | −0.025 / +0.026 |
| \|V\|, relative | 0.000 | −0.063 / +0.070 |
| \|B\|, relative | +0.008 | −0.11 / +0.24 |
| angle between B | 2.3° | 0.4° / 14.8° |
| angle between V | 2.1° | 0.1° / 11.9° |

No systematic frame offset (median rotation about X: V −0.04°, B −0.7°): AMDA's GSM agrees with our
GSE→GSM. Scatter symmetric. B differs most (cause not checked). Retrain: open.

Note: §2 cites the Nov 2024 THEMIS rebuild at `kaa:/DATA/michotte/Datasets/Missions/THEMIS/`; that
folder no longer exists (`Missions` was empty on 2026-12-16).
