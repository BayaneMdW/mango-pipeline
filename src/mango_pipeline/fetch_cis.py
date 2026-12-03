"""Cluster CIS operational modes, downloaded directly from CSA (stage 3 spec §5).

speasy cannot fetch ``C?_CP_CIS_MODES`` (CSA lists the dataset without parameters), so this module
asks the CSA TAP server for a tgz of CDF files, one request per calendar month, and caches the
decoded month as ``<cache>/<SC>/<YYYY-MM>.npz``. Mode samples come every ~5 s; FILLVAL (-1) samples
are dropped.
"""

import io
import logging
import tarfile
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pycdfpp

log = logging.getLogger(__name__)

CIS_SPACECRAFT: tuple[str, ...] = ("C1", "C3")
CIS_MISSING = 255  # mode of a 5 s point without a mode sample within the tolerance
MODE_TOLERANCE = np.timedelta64(5, "s")  # plan P3
CSA_URL = (
    "https://csa.esac.esa.int/csa-sl-tap/data?RETRIEVAL_TYPE=product&DATASET_ID={ds}"
    "&START_DATE={a}Z&END_DATE={b}Z&DELIVERY_FORMAT=CDF&DELIVERY_INTERVAL=all"
)
_RETRY_STATUS = {413, 429, 500, 502, 503, 504}

Downloader = Callable[[str], bytes]


@dataclass(frozen=True)
class CisModes:
    time: np.ndarray  # datetime64[ns], sorted, unique
    mode: np.ndarray  # uint8
    files: tuple[str, ...]  # CDF file names (they carry the CSA version, e.g. _V100917)


def dataset_id(sc: str) -> str:
    if sc not in CIS_SPACECRAFT:
        raise KeyError(f"no CIS modes for {sc!r}; expected one of {CIS_SPACECRAFT}")
    return f"{sc}_CP_CIS_MODES"


def csa_url(sc: str, t0: np.datetime64, t1: np.datetime64) -> str:
    def iso(t: np.datetime64) -> str:
        return str(np.datetime64(t, "s"))

    return CSA_URL.format(ds=dataset_id(sc), a=iso(t0), b=iso(t1))


def http_download(url: str, *, retries: int = 5, timeout_s: float = 300.0) -> bytes:
    """GET with retries and exponential backoff on 5xx/413/429 and network errors."""
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=timeout_s) as resp:  # noqa: S310 (fixed https host)
                return resp.read()
        except urllib.error.HTTPError as exc:
            if exc.code not in _RETRY_STATUS or attempt == retries - 1:
                raise
        except (urllib.error.URLError, TimeoutError):
            if attempt == retries - 1:
                raise
        wait = 2.0**attempt
        log.warning("CSA request failed, retrying in %.0f s: %s", wait, url)
        time.sleep(wait)
    raise AssertionError("unreachable")


def parse_tgz(data: bytes, sc: str) -> CisModes:
    """Decode a CSA tgz of ``C?_CP_CIS_MODES`` CDF files. An empty archive gives no samples."""
    ds = dataset_id(sc)
    times: list[np.ndarray] = []
    modes: list[np.ndarray] = []
    files: list[str] = []
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        for member in tar.getmembers():
            if not member.name.endswith(".cdf"):
                continue
            fh = tar.extractfile(member)
            if fh is None:
                continue
            cdf = pycdfpp.load(fh.read())
            if cdf is None:
                raise ValueError(f"cannot decode {member.name}")
            mode_var = cdf[f"cis_mode__{ds}"]
            fill = int(np.ravel(mode_var.attributes["FILLVAL"][0])[0])  # entry 0 is a 1-value list
            t = np.asarray(pycdfpp.to_datetime64(cdf[f"time_tags__{ds}"])).astype("datetime64[ns]")
            m = np.asarray(mode_var.values).astype(np.int64)
            ok = (m != fill) & (m >= 0) & (m <= 15)
            times.append(t[ok])
            modes.append(m[ok].astype(np.uint8))
            files.append(Path(member.name).name)
    if not times:
        return CisModes(np.empty(0, "datetime64[ns]"), np.empty(0, np.uint8), ())
    t_all, m_all = np.concatenate(times), np.concatenate(modes)
    order = np.argsort(t_all, kind="stable")
    t_all, m_all = t_all[order], m_all[order]
    keep = np.ones(len(t_all), dtype=bool)
    keep[1:] = t_all[1:] != t_all[:-1]  # duplicates: keep the first
    return CisModes(t_all[keep], m_all[keep], tuple(sorted(files)))


def _months(t0: np.datetime64, t1: np.datetime64) -> list[np.datetime64]:
    first = np.datetime64(t0, "M")
    last = np.datetime64(np.datetime64(t1, "ns") - np.timedelta64(1, "ns"), "M")
    return [first + np.timedelta64(k, "M") for k in range(int((last - first).astype(int)) + 1)]


def month_modes(sc: str, month: np.datetime64, cache_dir: Path, download: Downloader) -> CisModes:
    """One calendar month of modes, from the cache or CSA (then cached)."""
    path = cache_dir / sc / f"{np.datetime64(month, 'M')}.npz"
    if path.exists():
        with np.load(path) as z:
            return CisModes(z["time"], z["mode"], tuple(str(f) for f in z["files"]))
    a = np.datetime64(month, "M").astype("datetime64[ns]")
    b = (np.datetime64(month, "M") + np.timedelta64(1, "M")).astype("datetime64[ns]")
    modes = parse_tgz(download(csa_url(sc, a, b)), sc)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, time=modes.time, mode=modes.mode, files=np.array(modes.files, dtype=str))
    tmp.replace(path)
    return modes


def fetch_cis_modes(
    sc: str,
    t0: np.datetime64,
    t1: np.datetime64,
    cache_dir: Path,
    download: Downloader = http_download,
) -> CisModes:
    """Mode samples in ``[t0, t1)``, from the months that cover it."""
    parts = [month_modes(sc, m, cache_dir, download) for m in _months(t0, t1)]
    t = np.concatenate([p.time for p in parts])
    m = np.concatenate([p.mode for p in parts])
    inside = (t >= np.datetime64(t0, "ns")) & (t < np.datetime64(t1, "ns"))
    files = tuple(sorted({f for p in parts for f in p.files}))
    return CisModes(t[inside], m[inside], files)


def modes_on_bins(
    mode_time: np.ndarray,
    mode: np.ndarray,
    centres: np.ndarray,
    tolerance: np.timedelta64 = MODE_TOLERANCE,
) -> np.ndarray:
    """Mode of each 5 s point: the mode sample nearest its centre within ``tolerance``
    (inclusive; ties to the earlier sample), else ``CIS_MISSING`` (plan P3)."""
    out = np.full(len(centres), CIS_MISSING, dtype=np.uint8)
    if len(mode_time) == 0 or len(centres) == 0:
        return out
    mt = mode_time.astype("datetime64[ns]").astype(np.int64)
    c = centres.astype("datetime64[ns]").astype(np.int64)
    right = np.clip(np.searchsorted(mt, c), 0, len(mt) - 1)
    left = np.clip(right - 1, 0, len(mt) - 1)
    j = np.where(np.abs(c - mt[left]) <= np.abs(mt[right] - c), left, right)
    ok = np.abs(mt[j] - c) <= int(np.timedelta64(tolerance, "ns").astype(np.int64))
    out[ok] = mode[j[ok]]
    return out
