"""Stage 3 training: 1-min means, v1's block split, gradient boosting, metrics (spec §2–3, §6).

Pure functions: polars tables and numpy arrays in, models and numbers out. No file access.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.utils import shuffle

CIS_MISSING = 255


# ---- 1-min means (spec §3) ----


def _naive_ns(df: pl.DataFrame) -> pl.DataFrame:
    dtype = df.schema["time"]
    if isinstance(dtype, pl.Datetime) and dtype.time_zone is not None:
        df = df.with_columns(pl.col("time").dt.convert_time_zone("UTC").dt.replace_time_zone(None))
    return df.with_columns(pl.col("time").dt.cast_time_unit("ns"))


def minute_means(
    df5s: pl.DataFrame,
    features: Sequence[str],
    cis_modes_train: Sequence[int] | None = None,
) -> pl.DataFrame:
    """Mean of the 5 s rows whose ``time`` (bin centre) is in ``[t, t + 60 s)``, labelled ``t``;
    no minimum count; minutes with any NaN/null feature dropped. ``n_points`` counts the rows.

    With ``cis_modes_train`` (Cluster), a minute is kept only if every row has a ``cis_mode`` in
    that set (plan P2; 255 = missing never is).
    """
    df = _naive_ns(df5s).with_columns(pl.col("time").dt.truncate("1m").alias("minute"))
    aggs = [pl.col(f).cast(pl.Float64).fill_nan(None).mean().alias(f) for f in features]
    aggs.append(pl.len().alias("n_points"))
    if cis_modes_train is not None:
        ok = pl.col("cis_mode").is_in(list(cis_modes_train)).fill_null(False)
        aggs.append(ok.all().alias("_modes_ok"))
    out = df.group_by("minute").agg(aggs).sort("minute").rename({"minute": "time"})
    out = out.drop_nulls(subset=list(features))
    if cis_modes_train is not None:
        out = out.filter(pl.col("_modes_ok")).drop("_modes_ok")
    return out


def training_table(labels: pl.DataFrame, means: dict[str, pl.DataFrame]) -> pl.DataFrame:
    """Labelled minutes that have a 1-min mean: ``sc, time, region`` + features + ``n_points``,
    sorted by time then spacecraft (v1 sorted the joined table by time)."""
    parts = [
        labels.filter(pl.col("sc") == sc).join(m, on="time", how="inner") for sc, m in means.items()
    ]
    if not parts:
        raise ValueError("no stage 1+2 data for any labelled spacecraft")
    return pl.concat(parts).sort("time", "sc", maintain_order=True)


# ---- v1's train/test split (spec §2) ----


@dataclass(frozen=True)
class Split:
    train: np.ndarray  # row indices into the training table, in v1's shuffled order
    test: np.ndarray


def block_split(
    region: np.ndarray, n_blocks: int, test_size: float, split_seed: int, shuffle_seed: int
) -> Split:
    """v1's split. Per class (in table order, i.e. time-sorted): ``step = ceil(n / n_blocks)``,
    blocks ``[i·step, (i+1)·step)`` for ``i < n_blocks`` (trailing ones may be empty),
    ``train_test_split(blocks, test_size, random_state=split_seed)``; classes concatenated 0, 1, 2;
    then ``shuffle(random_state=shuffle_seed)`` of train and of test."""
    train_parts: list[np.ndarray] = []
    test_parts: list[np.ndarray] = []
    for c in (0, 1, 2):
        idx = np.flatnonzero(region == c)
        step = int(np.ceil(len(idx) / n_blocks))
        blocks = [idx[i * step : (i + 1) * step] for i in range(n_blocks)]
        tr, te = train_test_split(blocks, test_size=test_size, random_state=split_seed)
        train_parts.extend(tr)
        test_parts.extend(te)
    train = np.concatenate(train_parts).astype(np.int64)
    test = np.concatenate(test_parts).astype(np.int64)
    return Split(
        train=np.asarray(shuffle(train, random_state=shuffle_seed)),
        test=np.asarray(shuffle(test, random_state=shuffle_seed)),
    )


# ---- training ----


class FrozenInit(ClassifierMixin, BaseEstimator):
    """Wraps a fitted classifier so that sklearn's ``init`` uses its predictions as they are.

    ``GradientBoostingClassifier.fit`` calls ``init.fit(X, y)``: with a plain fitted model (v1),
    the "warm start" model is retrained on the new mission's data and nothing learned from its
    own labels is kept. ``fit`` here does nothing, so the new trees start from the frozen model.
    """

    classes_: np.ndarray  # pyright: ignore[reportUninitializedInstanceVariable]  # set by fit (sklearn)

    def __init__(self, model: Any = None):
        self.model = model

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> "FrozenInit":
        self.classes_ = self.model.classes_
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        return self.model.predict_proba(X)

    def predict(self, X: Any) -> np.ndarray:
        return self.model.predict(X)


WARM_START_MODES: tuple[str, ...] = ("frozen", "v1")


def train(
    X: np.ndarray,
    y: np.ndarray,
    gbc: dict[str, Any],
    init: Any = None,
    warm_start: str = "frozen",
    init_gbc: dict[str, Any] | None = None,
) -> GradientBoostingClassifier:
    """Fit a ``GradientBoostingClassifier(**gbc)``.

    ``init`` (a fitted model) with ``warm_start``:
    - ``"frozen"``: the new trees start from ``init``'s predictions (spec §2 intent).
    - ``"v1"``: as v1 did, an unfitted ``GradientBoostingClassifier(**init_gbc)`` is the ``init``,
      so sklearn fits it on this mission's data first (the THEMIS labels are not used).
    """
    if warm_start not in WARM_START_MODES:
        raise ValueError(f"warm_start {warm_start!r} not in {WARM_START_MODES}")
    init_est: Any = None
    if init is not None:
        if warm_start == "frozen":
            init_est = FrozenInit(init)
        else:
            if init_gbc is None:
                raise ValueError('warm_start="v1" needs init_gbc (the init mission\'s settings)')
            init_est = GradientBoostingClassifier(**init_gbc)
    model = GradientBoostingClassifier(**gbc, init=init_est)
    model.fit(X, y.astype(int))
    return model


# ---- metrics (spec §6) ----


def confusion(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """3×3 counts, rows = true class, columns = predicted (sklearn's convention)."""
    m = np.zeros((3, 3), dtype=np.int64)
    np.add.at(m, (y_true.astype(int), y_pred.astype(int)), 1)
    return m


def hss(cm: np.ndarray) -> np.ndarray:
    """Heidke skill score of each class against the other two."""
    n = cm.sum()
    out = np.empty(3)
    for c in range(3):
        a = cm[c, c]
        b = cm[:, c].sum() - a  # predicted c, not c
        cc = cm[c, :].sum() - a  # c, predicted other
        d = n - a - b - cc
        den = (a + cc) * (cc + d) + (a + b) * (b + d)
        out[c] = 2 * (a * d - b * cc) / den if den else np.nan
    return out


def accuracy(cm: np.ndarray) -> float:
    return float(np.trace(cm) / cm.sum()) if cm.sum() else float("nan")
