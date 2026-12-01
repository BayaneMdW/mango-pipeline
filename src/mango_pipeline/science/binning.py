"""Fixed UTC grid binning, labelled at the bin centre (pure numpy, no I/O)."""

from dataclasses import dataclass

import numpy as np

_NS = 1_000_000_000


def _to_ns(t: np.datetime64) -> int:
    return int(t.astype("datetime64[ns]").astype("int64"))


def bin_grid(t0: np.datetime64, t1: np.datetime64, bin_s: int) -> np.ndarray:
    """Bin starts of ``[t0, t1)``; both bounds must be multiples of ``bin_s`` since the epoch."""
    step = bin_s * _NS
    a, b = _to_ns(t0), _to_ns(t1)
    if a % step or b % step:
        raise ValueError(f"t0 and t1 must be multiples of {bin_s} s since the epoch")
    return np.arange(a, b, step, dtype="int64").astype("datetime64[ns]")


def bin_centres(starts: np.ndarray, bin_s: int) -> np.ndarray:
    """Centre labels ``start + bin_s / 2``."""
    return starts + np.timedelta64(bin_s * _NS // 2, "ns")


@dataclass
class BinAccumulator:
    sums: np.ndarray  # (n_bins, ncomp) float
    n_valid: np.ndarray  # (n_bins,) int64
    n_flagged: np.ndarray  # (n_bins,) int64

    @classmethod
    def zeros(cls, n_bins: int, ncomp: int) -> "BinAccumulator":
        return cls(
            np.zeros((n_bins, ncomp)),
            np.zeros(n_bins, dtype=np.int64),
            np.zeros(n_bins, dtype=np.int64),
        )

    def add(
        self,
        time: np.ndarray,
        values: np.ndarray,
        flagged: np.ndarray,
        t0: np.datetime64,
        bin_s: int,
    ) -> None:
        """Accumulate samples into bins ``[t0 + i bin_s, t0 + (i+1) bin_s)``.

        Flagged samples are counted but excluded from the sums; samples outside the grid are ignored.
        """
        n_bins = len(self.n_valid)
        offset = time.astype("datetime64[ns]").astype("int64") - _to_ns(t0)
        idx = np.floor_divide(offset, bin_s * _NS)
        inside = (idx >= 0) & (idx < n_bins)
        good = inside & ~flagged
        bad = inside & flagged
        self.n_valid += np.bincount(idx[good], minlength=n_bins)
        self.n_flagged += np.bincount(idx[bad], minlength=n_bins)
        for c in range(self.sums.shape[1]):
            self.sums[:, c] += np.bincount(idx[good], weights=values[good, c], minlength=n_bins)

    def means(self) -> np.ndarray:
        """Per-bin means; NaN where no valid sample."""
        out = np.full_like(self.sums, np.nan)
        np.divide(self.sums, self.n_valid[:, None], out=out, where=self.n_valid[:, None] > 0)
        return out
