# CLAUDE.md

Guidance for Claude Code in this repository.

## What this is

`mango-pipeline` builds the MANGO dataset (spacecraft data classified by region, paired with upstream
solar wind, positions normalised between boundary models) from public archives through speasy. It is
**standalone**: it does not depend on `space-mango`; the MANGO server adapts to what this produces.
Design in progress; decisions are recorded in the spec under `docs/` once written.

Work on a branch, never commit on `main`.

## speasy cheat sheet

Pinned to **speasy 1.9.1**, checked 2026-10-22 by real calls and by reading the installed source.
Anything not checked is marked UNVERIFIED. AMDA is down and must not be relied on
(`SPEASY_CORE_DISABLED_PROVIDERS=amda`).

### Key facts

- **speasy never cleans data on its own.** `get_data` returns raw values and keeps
  FILLVAL/VALIDMIN/VALIDMAX in `.meta`. Clean explicitly (§2). Quality flags are never applied.
- **Never trust CSA VALIDMIN/VALIDMAX.** They are the per-file data min/max, not physical limits
  (C1 HIA density: [0.0067, 63.6] one day, [0.0196, 42.3] the next). `merge` keeps the first
  chunk's meta, so `clamp_with_nan()` silently NaNs good data. Pass explicit bounds for CSA.
- **`speasy.signal` does not average.** `resample` is `np.interp` (point interpolation, no binning,
  fills interpolated straight through). Do the 5 s means yourself, after masking.
- **speasy has no coordinate transforms.** Do GSE→GSM elsewhere (spacepy).
- **Silent traps:**
  - `v["str":"str"]` returns the WHOLE variable.
  - A naive `datetime` slice is read as LOCAL time, whereas `get_data` reads naive times as UTC.
    Always slice with `np.datetime64`.
  - An invalid SSC `coordinate_system` returns `None`.
  - `disable_cache`/`disable_proxy` are ignored for CDA products served by FILE/BEST.

### 1. Addressing products

```python
import speasy as spz
v = spz.get_data("cda/OMNI_HRO_1MIN/proton_density", "2015-03-17", "2015-03-18")  # provider/DATASET/PARAM
v = spz.get_data("csa/C1_CP_FGM_SPIN/B_vec_xyz_gse__C1_CP_FGM_SPIN", t0, t1)
v = spz.get_data("ssc/mms1", t0, t1, coordinate_system="gsm")                      # trajectory, km
```

- **Inventories** (flat dicts keyed by uid): `fi = spz.inventories.flat_inventories.cda` gives
  `fi.datasets`, `fi.parameters`.
  - Parameters of one dataset: `[k for k in fi.parameters if k.startswith("THA_L2_MOM/")]`.
  - A `ParameterIndex` carries the master-CDF attributes (`FILLVAL`, `UNITS`, `VIRTUAL`,
    `start_date`/`stop_date`).
  - Date ranges: `spz.cda.parameter_range(...)`, `spz.csa.dataset_range(...)`,
    `spz.ssc.parameter_range("cluster3")`.
- **Lists:** `get_data([p1, p2], t0, t1)` returns `[v1, v2]`. `get_data(p, [[a, b], [c, d]])` returns
  one variable per range.
- **Unknown kwargs** raise `TypeError` listing the allowed ones. CDA allows: `disable_cache`,
  `prefer_cache`, `disable_proxy`, `progress`, `if_newer_than`, `method`.

### 2. Fill values, bad values, valid ranges

| API | Signature | Effect | Copy? |
|---|---|---|---|
| `v.fill_value` | property | `meta["FILLVAL"]`, often a 1-element list | n/a |
| `v.valid_range` | property | `(VALIDMIN, VALIDMAX)`, may be per component | n/a |
| `replace_fillval_by_nan` | `(inplace=False, convert_to_float=False)` | `== FILLVAL` becomes NaN | copy unless inplace |
| `clamp_with_nan` | `(inplace=False, valid_min=None, valid_max=None, convert_to_float=False)` | outside [min, max] becomes NaN, element-wise; an explicit bound overrides meta for that side | copy unless inplace |
| `sanitized` | `(drop_fill_values=True, drop_out_of_range_values=True, drop_nan_and_inf=True, valid_min=None, valid_max=None)` | **drops whole time rows** where ANY component is fill, NaN/inf or out of range | new variable (a view) |

- **Integer data:** call with `convert_to_float=True` (DST1800 is int32, FILLVAL 99999); otherwise
  `ValueError`.
- **When fills are not masked:** if FILLVAL is missing, a string, or does not fit the dtype, a
  warning is logged and the data comes back unchanged.
- **THEMIS MOM** has FILLVAL `[nan]` and the data already holds NaN.
- **Fill vs VALIDMIN:** the fill is usually below VALIDMIN, but still call `replace_fillval_by_nan`
  explicitly.
- **Masks:** `v > 0` and `np.isfinite(v)` reduce per row to `(N, 1)` with `np.all`. Use `v.values`
  for element-wise masks.
- **Quality flags** are never applied. They live in separate variables (`tha_peim_data_quality`,
  `mms1_fgm_flag_srvy_l2`, `mms1_dis_errorflags_fast`, and CSA `quality_MOM__…_QUALITY`).
- **CDAWeb server-side filtered variants** (`tha_fgs_gsmQ`, `tha_peim_densityQ`,
  `mms1_fgm_b_gsm_srvy_l2_clean`) are virtual, so API only.
- **`speasy.signal`:**
  - `resampling.resample(var, dt_s)` and `resampling.interpolate(ref, var)` use `np.interp`.
  - `filtering.sosfiltfilt(sos, var)` assumes a regular time axis.
  - None of them masks fills or handles gaps.

```python
v = v.replace_fillval_by_nan(convert_to_float=True)                 # CDAWeb
c = c.replace_fillval_by_nan().clamp_with_nan(valid_min=0, valid_max=1e3)  # CSA: explicit bounds only
```

### 3. SpeasyVariable essentials

- **Basic attributes:**
  - `.values` is always 2-D `(N, ncomp)`.
  - `.time` is `datetime64[ns]` UTC, timezone-free.
  - `.columns` gives component labels: `['Bx GSM', …]`; `['x','y','z']` for CSA moments (V), `['Bx','By','Bz']` for CSA FGM
    (checked by real call 2026-12-01); `['X','Y','Z']` for
    SSC.
  - `.unit`, `.meta`, `.name`.
- **Slicing:**
  - `v[np.datetime64(a):np.datetime64(b)]` is half-open `[a, b)` and returns a **view sharing
    memory**.
  - Integer and boolean-mask slicing also work.
  - `.copy()`, `.astype(float)`.
- **Conversions:**
  - `.to_dataframe()` gives pandas with a DatetimeIndex.
  - There is no `to_polars`; use `pl.from_pandas(v.to_dataframe().reset_index())`.
  - `np.asarray(v)` fails; use `v.values`.
- **`from speasy.products.variable import merge`; `merge([v1, None, …])`:**
  - Sorts the pieces and cuts overlaps.
  - Returns `None` if all inputs are None.
  - **Keeps the first chunk's meta.**

### 4. Cache, freshness, proxy, config

- **Config:**
  - Env vars `SPEASY_<SECTION>_<ENTRY>` override `~/.config/speasy/config.ini`. Prefer them in the
    pipeline, because `spz.config.X.Y.set()` writes config.ini permanently.
  - `SPEASY_CACHE_PATH`, `SPEASY_CACHE_SIZE` (default 20 GB), `SPEASY_PROXY_ENABLED=false`,
    `SPEASY_CDAWEB_PREFERRED_ACCESS_METHOD=API|FILE|BEST` (default BEST).
- **Proxy:**
  - `https://sciqlop.lpp.polytechnique.fr/cache` is on by default (used for CDA-API, CSA, SSC). If it
    fails, speasy falls back to upstream.
  - CDAWeb `pub/` URLs are rewritten to the LPP mirror, so even FILE mode downloads through LPP.
- **Freshness by provider:**
  - **CDA FILE** (OMNI_HRO_1MIN, MMS1 FGM srvy, MMS1 FPI fast DIS-MOMS): the whole upstream CDF is
    cached under its versioned URL, revalidated with a HEAD request (Last-Modified). The highest
    `_vX.Y.Z` wins. A reprocessed file is picked up within about 24 h.
  - **CDA API** (virtual variables: all THEMIS L2 FGM/MOM, OMNI2 DST1800, `_clean`/`Q` variants):
    12 h fragments, kept 7 days. There is no file-level provenance.
  - **CSA:** 12 h fragments, versioned by the dataset's `date_last_update`. Any CSA update
    invalidates them.
  - **SSC:** fixed cache version, so it never expires. Use `disable_cache=True` if orbits are
    revised.
- **Provenance to record per chunk:**
  - speasy version and product id.
  - CSA: `spz.csa.product_last_update(product)`.
  - CDA FILE: the versioned CDF URLs found in the cache (internal API, may break):
    `[(k, cache.get_item(k).version) for k in cache.entries() if k.endswith(".cdf")]` with
    `from speasy.core import cache`.
  - Our own checksum of the fetched values, used for change detection.

### 5. Chunking, missing data, errors

- **Automatic splitting:** `get_data` splits large requests itself and merges the pieces (CDA-API and
  CSA: 7 days; SSC: 60 days; CDA FILE: per upstream file). Still loop over month-sized (or smaller)
  chunks ourselves and write Parquet per chunk, to bound memory (MMS FGM srvy is about 1.4 M
  rows/day) and to allow restarts.
- **No data:**
  - Outside the inventory range: `None`.
  - A gap inside the range: `None` **or an empty variable**. Always test
    `v is None or len(v) == 0`.
- **Errors:**
  - HTTP is retried 5× with backoff on 5xx/413/429; timeout 60 s (5 min through the proxy).
  - Other CDA errors raise `CdaWebException`.
  - CSA is disabled if the `HTTP_PROXY` env var is set.

### 6. Provider gotchas

- **CDA:**
  - Ids are `DATASET/VARIABLE` as in CDAWeb (`THA_L2_MOM/tha_peim_velocity_gsm`).
  - Frames: FPI moments are GSE/DBCS only; MMS FGM and THEMIS have GSM.
  - FILLVAL: THEMIS MOM NaN, THEMIS FGM -1e30, MMS -1e31, OMNI_HRO 999.99 (float32, no NaNs).
- **CSA:**
  - Ids are `DATASET/param__DATASET`
    (`C1_CP_CIS-HIA_ONBOARD_MOMENTS/velocity_gse__C1_CP_CIS-HIA_ONBOARD_MOMENTS`).
  - **GSE only**, plus ISR2/SCS.
  - Units are CEF strings (`"km s^-1"`); FILLVAL is -1e31 for HIA and -1e30 for FGM.
  - Coverage: C1 HIA moments end 2020-06-17; D1 FGM covers 2004-01-08 to 2007-12-31.
- **SSC:**
  - Returns `Position` in **km**, with no FILLVAL.
  - Cadence comes from the inventory `Resolution` field (60 s for mms1).
  - Frames: `gse` (default), `gsm`, `sm`, `geo`, `gm`, `geitod`, `geij2000`.
  - Ids: cluster1, cluster3, doublestar1, mms1, themisa..themise.

UNVERIFIED: how fresh the SciQLop proxy's own cache is; whether CDAWeb ever reprocesses a file
without renaming it.

Sources (speasy 1.9.1 source, `site-packages/speasy/`):
- `products/variable.py`: replace_fillval_by_nan :738, clamp_with_nan :773, sanitized :822, merge :1023.
- `core/data_containers.py`: fill mask :28; string-slice and naive-datetime handling :82.
- `data_providers/{cda,csa,ssc}/__init__.py`.
- Docs: https://speasy.readthedocs.io/en/latest/user/configuration.html, `…/cdaweb/cdaweb.html`,
  `…/sscweb/sscweb.html`.
- Changelog: https://raw.githubusercontent.com/SciQLop/speasy/main/HISTORY.rst.
