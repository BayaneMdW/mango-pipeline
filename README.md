# mango-pipeline

Builds the MANGO dataset — spacecraft observations of Earth's magnetosphere classified by region
(magnetosphere, magnetosheath, solar wind), paired with upstream solar-wind conditions, and
spatially normalised between boundary models — from public archives (CDAWeb, ESA CSA, SSCWeb)
accessed through [speasy](https://github.com/SciQLop/speasy).

The datasets it produces are the ones served by the MANGO server
([space-mango](https://github.com/LaboratoryOfPlasmaPhysics/mango)) and archived on Zenodo.
This package is standalone: it does not depend on `space-mango`.

Status: stages 1+2 (spacecraft data at 5 s, OMNI L1 at 1 min) implemented on `feat/stage1-2`;
stages 3–9 in design. Specs are in `docs/specs/`.

## Install

Requires Python ≥ 3.11 and [uv](https://docs.astral.sh/uv/).

```sh
uv sync            # add --python 3.13 if your default python3 is newer than h5py supports
```

## Usage

```sh
uv run mango-pipeline spacecraft --sc THA --year 2015   # THA THB THC THD THE C1 C3 MMS1 DS1
uv run mango-pipeline omni --year 2015
uv run mango-pipeline spacecraft --sc THA --year 2015 --force   # rebuild current months too
```

Each command builds every month of the year and prints one line per month:

```
THA 2015-03 built 412345 rows flagged B=812 Np=40 V=95 T=33
THA 2015-04 skipped 398210 rows flagged B=790 Np=38 V=91 T=30
```

Status is `built`, `skipped` (output already current), `empty` (no row; the JSON says why) or
`error` (the month failed; the others still run). Exit code: 1 if any month failed, 2 on a usage
or environment problem (unknown spacecraft, `HTTP_PROXY` set for a CSA spacecraft), 0 otherwise.

Output goes to `$MANGO_PIPELINE_OUTPUT` (default `output_root` in
`src/mango_pipeline/data/pipeline.toml`):
`spacecraft/sc=<SC>/year=<YYYY>/<YYYY-MM>.parquet` and `omni/year=<YYYY>/<YYYY-MM>.parquet`, each
with a provenance `.json`. A month is rebuilt only if its code, configuration, library versions
or fetched data changed.

Environment:

- `HTTP_PROXY` must not be set at all (even empty) for C1, C3 and DS1: speasy then disables the
  CSA provider. The command refuses to start in that case.
- AMDA is disabled automatically (`SPEASY_CORE_DISABLED_PROVIDERS`).

## Full build in parallel

`processes` in `pipeline.toml` runs the months of one call in parallel (default 1; about 30 on
`kaa`). Across spacecraft and years, run one process per (spacecraft, year), for example with GNU
parallel:

```sh
parallel -j 4 --joblog build.log uv run mango-pipeline spacecraft --sc {1} --year {2} \
  ::: THA THB THC THD THE ::: $(seq 2007 2026)
parallel -j 4 --retry-failed --joblog build.log   # re-run only the failed (sc, year)
```

All jobs share one speasy cache and go through the LPP proxy, so start at 4 jobs. A failed
(spacecraft, year) exits 1 and can be re-run on its own: current months are skipped.
