"""Resolve a 13F CUSIP to the ticker it traded under on a given date.

1. SEC fails-to-deliver files (point in time): the symbol whose observed window
   contains the date, else the closest window in time.
2. OpenFIGI (current mapping) as a fallback.
"""
from datetime import date
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


@lru_cache(maxsize=1)
def _tables():
    ftd = pd.read_csv(DATA / "cusip_symbols.csv", dtype={"cusip": str, "symbol": str},
                      parse_dates=["first_seen", "last_seen"])
    by_cusip = {}
    for c, g in ftd.groupby("cusip"):
        by_cusip[c] = (g["symbol"].tolist(),
                       g["first_seen"].values.astype("datetime64[D]").astype(np.int64),
                       g["last_seen"].values.astype("datetime64[D]").astype(np.int64))
    figi = {}
    p = DATA / "cusip_map.csv"
    if p.exists():
        f = pd.read_csv(p, dtype=str).dropna(subset=["ticker"])
        figi = dict(zip(f["cusip"], f["ticker"]))
    return by_cusip, figi


@lru_cache(maxsize=200_000)
def _resolve(cusip: str, day: int) -> tuple[str | None, str]:
    by_cusip, figi = _tables()
    rec = by_cusip.get(cusip)
    if rec is not None:
        syms, first, last = rec
        gap = np.where((first <= day) & (day <= last), 0,
                       np.minimum(np.abs(day - first), np.abs(day - last)))
        return normalize(syms[int(np.argmin(gap))]), "sec_ftd"
    if cusip in figi:
        return normalize(figi[cusip]), "openfigi"
    return None, "unmapped"


def resolve(cusip: str, on) -> tuple[str | None, str]:
    day = int(np.datetime64(pd.Timestamp(on).date(), "D").astype(np.int64))
    return _resolve(cusip, day)


def normalize(sym: str) -> str:
    """Class shares as BRK-B (EODHD / Yahoo style)."""
    return sym.replace("/", "-").replace(".", "-").strip()
