# Stage 8 design: assembly of the distributed datasets

Status: validated, 2026-12-03. No implementation plan yet. Source: design session with Bayane Michotte de Welle, 2026-12-02/03.
Sections marked **Decided** were agreed in that session. **Default** means proposed and not objected to.
Every number below is a config setting; the values given are the defaults.

## 1. Scope

- **In:** cut the three distributed datasets (MSP, MSH, SW) from the per-spacecraft master tables
  (stages 1–7), compute normalised positions with error-based clipping, rename to v1-style names and write
  one Parquet file per region with a manifest and a README.
- **Out:** coordinate frames (SWI, PGSM) and the aberration correction: provided by `space-mango` from the
  columns in the files. Hosting (Zenodo, server): stage 9. The article text is not changed for now.
- **v1 reference:** `kaa:/home/michotte/These/Articles/5_dataset/make_big_dataset_{magnetosphere,magnetosheath,solar_wind}.ipynb`;
  article draft `Articles/6_MANGO/Old_version/MANGO_nat_sci_data.pdf` (Tables 4–7), local copy.

## 2. v1 findings (fixed, not reproduced)

1. Joins by position (`pd.concat(axis=1)`), with a time/spacecraft check on the first join only.
2. Three pickles (MSP 21.8 GB, MSH 15.6 GB, SW 1.7 GB), pandas-only, no checksum or version record.
3. MSP has `tilt` (radians, every row); MSH has none, although the article lists it.
4. One quantity under two names: MSP's r/R_mp saved as `R_norm`, renamed `D_msp` later; MSH kept `R_norm`;
   the article says `D_msh`.
5. Hidden cuts in normalisation (stage 7 spec §2.2) and a fixed ±0.1 clipping margin in R_norm, whatever
   the local magnetosheath thickness or model error.
6. Article/data mismatches: §3.3 says unpaired points are discarded, the files keep them (84.3 M MSP rows);
   Eq. 1 gives D_msp = (R_mp − r)/R_mp while Table 5 and Eq. 4 imply r/R_mp; `Ma_sw` given in km/s.

## 3. What is distributed (Decided)

- Only the three region datasets go to Zenodo and the server. The per-spacecraft master tables stay with the
  pipeline (kaa) and are rebuilt on demand; a separate Zenodo record of them remains possible later.
- **Rows:** every 5 s point whose stage 4 `region` is that region; no other cut. Points without solar wind
  pairing or without position normalisation are **kept**, with NaN in the OMNI and normalised columns.

## 4. Columns and names (Decided)

v1-style names; stage 8 renames from the pipeline names (master tables keep theirs).

| Name | Content | Pipeline source | MSP | MSH | SW |
|---|---|---|---|---|---|
| `time` | 5 s bin centre, UTC | `time` | ✓ | ✓ | ✓ |
| `SC` | spacecraft: THA … THE, C1, C3, MMS1, DS1 (v1 wrote `MMS`) | file key | ✓ | ✓ | ✓ |
| `Bx By Bz` | B, GSM (nT) | same | ✓ | ✓ | ✓ |
| `Np` | ion density (cm⁻³) | same | ✓ | ✓ | ✓ |
| `Vx Vy Vz` | ion velocity, GSM (km/s) | same | ✓ | ✓ | ✓ |
| `Tp` | ion temperature (K) | same | ✓ | ✓ | ✓ |
| `X Y Z` | position, GSM (R_E); v1 `X_gsm …` | `X Y Z` | ✓ | ✓ | ✓ |
| `tilt` | dipole tilt (**degrees**; v1 radians) | `tilt` | ✓ | ✓ | ✓ |
| `SW_pairing` | an OMNI minute was found at t − lag | `omni_Np` not null | ✓ | ✓ | – |
| `Bx_imf By_imf Bz_imf` | IMF, GSM (nT) | `omni_Bx …` | ✓ | ✓ | – |
| `Np_sw Vx_sw Vy_sw Vz_sw Tp_sw Pd_sw Beta_sw Ma_sw` | solar wind | `omni_Np … omni_Ma` | ✓ | ✓ | – |
| `cone_imf clock_imf` | IMF angles (degrees), new | `omni_cone omni_clock` | ✓ | ✓ | – |
| `lag_sw` | stage 5 lag (s), new | `lag` | ✓ | ✓ | ✓ |
| `R_mp` | magnetopause distance in the point's direction (R_E) | `R_mp` | ✓ | ✓ | – |
| `R_bs` | bow shock distance in the point's direction (R_E) | `R_bs` | – | ✓ | ✓ |
| `D_msp` / `D_msh` | normalised distance after clipping (§5) | `R_norm` | `D_msp` | `D_msh` | – |
| `Norma_pos` | normalised position available | §5 | ✓ | ✓ | – |
| `X_norm Y_norm Z_norm` | normalised position, GSM (R_E); v1 `X_gsm_norm …` | §5 | ✓ | ✓ | – |
| | **total** | | **35** | **36** | **16** |

- **Not distributed** (they stay in the master tables): `n_B`, `n_mom`, `class`, `p_msp p_msh p_sw`,
  `cis_mode`, `region`, `reject`, `omni_fallback`, `omni_filled`, `pairing_fallback`,
  `boundary_models_crossed`, `R theta phi`.
- **No SWI or PGSM columns** (v1 MSH had 9): `space-mango` computes them from `Vx_sw Vy_sw Vz_sw`,
  `Bx_imf By_imf Bz_imf` and the row's vectors, and handles the aberration once.

## 5. Normalised positions and clipping (Decided)

Computed here, not stored in the master tables (stage 7 spec §1). Each point keeps its direction (θ, φ)
and is moved radially between **average boundaries**: Shue 1998 magnetopause and Jelínek 2012 bow shock with
Pd = 2 nPa, Bz = 0 (as v1), evaluated in the point's direction.

```
MSP:  r_norm = D_msp · R_mp_avg(θ, φ)                       D_msp = r / R_mp
MSH:  r_norm = R_mp_avg + D_msh · (R_bs_avg − R_mp_avg)     D_msh = (r − R_mp)/(R_bs − R_mp)
```

**Clipping margin proportional to the model errors:** margin_b(θ) = k · (a_b + b_b · (1 − cos θ)) R_E for
boundary b ∈ {MP, BS}, with **k = 1** and a_b, b_b fitted on the stage 6 out-of-fold errors (stage 6 spec §9)
and read from the served models' metadata.

| Point (stage 7 R_norm unclipped) | `D_msp` / `D_msh` | normalised position | `Norma_pos` |
|---|---|---|---|
| MSH, 0 ≤ R_norm ≤ 1; MSP, R_norm ≤ 1 | R_norm | computed | true |
| MSH, r < R_mp but R_mp − r ≤ margin_MP(θ) | **0** | on the average magnetopause | true |
| MSH, r > R_bs but r − R_bs ≤ margin_BS(θ) | **1** | on the average bow shock | true |
| MSP, r > R_mp but r − R_mp ≤ margin_MP(θ) | **1** | on the average magnetopause | true |
| beyond the margin | NaN | NaN | false |
| R_norm empty (no OMNI, X < −20 R_E, models crossed) | NaN | NaN | false |

- The margin is in R_E around the boundary the point crossed, so it means the same whatever the local
  magnetosheath thickness. MSP has no lower cut (v1's 0.75 is gone).
- `D`, the normalised position and `Norma_pos` always agree. The unclipped value stays in the master tables
  and can be recomputed from `R_mp`, `R_bs` and `X Y Z`.
- Estimate on v1's crossings (2026-12-03, 10 grouped folds, stage 6 recipe): MP a = 0.52, b = 0.43 R_E
  (0.52 subsolar → 0.95 at 90°); BS a = 0.64, b = 0.70 R_E (0.64 → 1.34). Beyond 90° the BS error is
  larger than the fit (1.8–2.1 R_E, few crossings); bias stays within ±0.1 R_E at all θ.

## 6. Files (Decided; layout inside the files Default)

```
MANGO_v2/
├── MSP.parquet   MSH.parquet   SW.parquet     one file per region, all spacecraft (as v1)
├── manifest.json
└── README.md
```

- **Default** inside each file: rows sorted by `SC`, then `time`; row groups of about one spacecraft-month
  (filtered reads touch only those groups); floats as **float32** (about half the size, ~7 significant
  digits, above instrument precision); `time` as a UTC timestamp; `SC` as a dictionary-encoded string;
  `SW_pairing`, `Norma_pos` boolean.
- **manifest.json (Default):** per file the rows, time range per spacecraft and SHA-256; the data version,
  the release end date, the stage 3 and stage 6 model versions and the pipeline commit.
- **README.md (Default):** column dictionary with units, the flag and clipping rules with the fitted a, b,
  and the changes since v1 (names, tilt in degrees, no hidden cuts, clipping, `MMS1`, no SWI columns).

## 7. Report and lifecycle (Default)

- Report: rows per region and spacecraft next to v1's Table 4 (MSP 84.3 M classified / 75.9 M paired /
  54.7 M normalised; MSH 50.7 / 46.9 / 44.9 M; SW 17.0 M); fraction paired, normalised, clipped and beyond
  the margin, per region, spacecraft and 10° θ bin.
- Rebuilt from the master tables at each release; files are never edited; each release is a new Zenodo
  version.

## Notes

- Expected size: about 150 M rows today, more with 2021–2026; at float32 roughly 10–20 GB in all, within
  Zenodo's 50 GB per record.
- The estimate of §5 used scratch scripts (not committed) on v1's `*_crossings_V2.pkl` and `*_omni_V2.pkl`.
