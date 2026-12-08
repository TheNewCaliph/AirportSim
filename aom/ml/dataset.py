"""Load, clean, label, engineer and split the BTS on-time data (Project Scope 5.8).

1. **Load** the 12 monthly zips (only the columns we need).
2. **Clean**: drop diverted flights and rows with missing times; cancellations
   are kept aside (a stretch goal predicts them).
3. **Label** each departure delay as 0 (under 15 min), 1 (15-60) or 2 (over 60).
4. **Features**, month by month, using only information known before the
   scheduled departure (see :mod:`aom.ml.features`).
5. **Restrict** to the 30 busiest origin airports and sample down to about one
   million rows, the same share from every month.
6. **Split by time**, never at random: January-August train, September-October
   validation, November-December test.

The processed table is cached in ``data/processed/`` (git-ignored).
"""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from aom.ml import features as feat
from aom.ml.bts_download import DEFAULT_DIR, DEFAULT_YEAR, file_name

RAW_COLUMNS: tuple[str, ...] = (
    "Month",
    "DayofMonth",
    "DayOfWeek",
    "Reporting_Airline",
    "Tail_Number",
    "Origin",
    "Dest",
    "CRSDepTime",
    "DepDelay",
    "Cancelled",
    "Diverted",
    "Distance",
)
TRAIN_MONTHS = tuple(range(1, 9))
VALID_MONTHS = (9, 10)
TEST_MONTHS = (11, 12)
TOP_AIRPORTS = 30
TARGET_ROWS = 1_000_000
CACHE = Path("data/processed/bts_features.pkl")
SEED = 2025


def label(delay_minutes: pd.Series) -> pd.Series:
    """0 under 15 minutes (including early), 1 for 15-60, 2 over 60. O(n)."""
    values = delay_minutes.to_numpy(dtype=float)
    out = np.where(values > 60, 2, np.where(values >= 15, 1, 0))
    return pd.Series(out, index=delay_minutes.index, dtype="int8")


def read_month(path: Path) -> pd.DataFrame:
    """One monthly zip as a DataFrame of the needed columns. O(rows)."""
    with zipfile.ZipFile(path) as archive:
        name = next(n for n in archive.namelist() if n.endswith(".csv"))
        with archive.open(name) as handle:
            frame = pd.read_csv(handle, usecols=list(RAW_COLUMNS), low_memory=False)
    return frame


def clean(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(flights that operated, cancelled flights). Diverted and incomplete rows dropped. O(n)."""
    frame = frame[frame["Diverted"].fillna(0) == 0]
    cancelled = frame[frame["Cancelled"].fillna(0) == 1]
    flown = frame[(frame["Cancelled"].fillna(0) == 0)]
    flown = flown.dropna(subset=["DepDelay", "CRSDepTime", "Origin", "Dest", "Distance"])
    return flown.reset_index(drop=True), cancelled.reset_index(drop=True)


def engineer(frame: pd.DataFrame) -> pd.DataFrame:
    """Add the pre-departure features and the label to one month's flights. O(n log n)."""
    hours = (frame["CRSDepTime"].astype(int) // 100).clip(0, 23).astype(int)
    dates = frame["DayofMonth"].astype(int)
    origins = frame["Origin"].astype(str)
    tails = frame["Tail_Number"].fillna("").astype(str)
    times = frame["CRSDepTime"].astype(int)
    out = pd.DataFrame(
        {
            "hour": hours.to_numpy(),
            "day_of_week": frame["DayOfWeek"].astype(int).to_numpy(),
            "month": frame["Month"].astype(int).to_numpy(),
            "airline": frame["Reporting_Airline"].astype(str).to_numpy(),
            "origin": origins.to_numpy(),
            "dest": frame["Dest"].astype(str).to_numpy(),
            "distance": frame["Distance"].astype(float).to_numpy(),
        }
    )
    out["congestion"] = feat.congestion(origins.tolist(), dates.tolist(), hours.tolist())
    prev, has, missing = feat.previous_delay(
        tails.tolist(), dates.tolist(), times.tolist(), frame["DepDelay"].astype(float).tolist()
    )
    out["prev_delay"] = np.clip(np.asarray(prev, dtype=float), -30, 300)
    out["has_prev"] = np.asarray(has, dtype="int8")
    out["tail_missing"] = np.asarray(missing, dtype="int8")
    out["label"] = label(frame["DepDelay"]).to_numpy()
    return out


def build(
    raw_dir: Path = DEFAULT_DIR,
    year: int = DEFAULT_YEAR,
    months: tuple[int, ...] = tuple(range(1, 13)),
    target_rows: int = TARGET_ROWS,
    cache: Path | None = CACHE,
    verbose: bool = True,
) -> pd.DataFrame:
    """The whole processed table, from the cache if it is there. O(total rows log rows)."""
    if cache is not None and cache.exists():
        return pd.read_pickle(cache)
    parts = []
    for month in months:
        path = raw_dir / file_name(year, month)
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing: run python scripts/download_bts.py")
        flown, _ = clean(read_month(path))
        parts.append(engineer(flown))
        if verbose:
            print(f"month {month:2d}: {len(flown):,} flights")
    table = pd.concat(parts, ignore_index=True)
    busiest = table["origin"].value_counts().head(TOP_AIRPORTS).index
    table = table[table["origin"].isin(busiest)]
    if len(table) > target_rows:
        share = target_rows / len(table)
        table = table.groupby("month", group_keys=False).sample(frac=share, random_state=SEED)
    table = table.sort_values(["month", "hour"], kind="stable").reset_index(drop=True)
    table["origin"] = feat.group_rare(table["origin"].tolist(), list(busiest))
    top_dest = table["dest"].value_counts().head(60).index
    table["dest"] = feat.group_rare(table["dest"].tolist(), list(top_dest))
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        table.to_pickle(cache)
    return table


def split(table: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(train, validation, test) by month. O(n)."""
    return (
        table[table["month"].isin(TRAIN_MONTHS)].reset_index(drop=True),
        table[table["month"].isin(VALID_MONTHS)].reset_index(drop=True),
        table[table["month"].isin(TEST_MONTHS)].reset_index(drop=True),
    )
