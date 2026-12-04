"""Performance curves of selected 13F managers, each copied on its own, plus SPY and QQQ.

Rule for each manager: the top N positions of each 13F (no options), weighted by reported
value, bought at the close of the session after the filing deadline (quarter end + 45 days)
and held until the next one. Dividends included (total-return prices), no fees.
Writes docs/data.json for the site.
"""
from __future__ import annotations

import json
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import backtest as bt  # noqa: E402
import books as bk  # noqa: E402
import prices  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA, DOCS = ROOT / "data", ROOT / "docs"
NY = ZoneInfo("America/New_York")


def r5(x):
    return None if x is None or not np.isfinite(x) else round(float(x), 5)


def clone(fund: str, books: dict, raw: pd.DataFrame, ff: pd.DataFrame) -> pd.Series:
    rebals = sorted(r for f, r in books if f == fund)
    sessions = raw.index
    nav = pd.Series(index=sessions, dtype=float)
    value = 1.0
    for k, r in enumerate(rebals):
        w = books[(fund, r)]
        end = rebals[k + 1] if k + 1 < len(rebals) else None
        seg = sessions[(sessions >= r) & ((sessions < end) if end is not None else True)]
        sh = w * value / raw.loc[r, w.index]
        nav.loc[seg] = ff.loc[seg, w.index].values @ sh.values
        if end is not None:
            value = float(ff.loc[end, w.index].values @ sh.values)
    return nav.dropna()


def window_return(s: pd.Series, start, annualize=False):
    s = s.dropna()
    if s.empty or s.index[0] > pd.Timestamp(start) + pd.Timedelta(days=7):
        return None
    a = s.asof(pd.Timestamp(start))
    tot = s.iloc[-1] / a - 1
    if annualize:
        years = (s.index[-1] - pd.Timestamp(start)).days / 365.25
        return (1 + tot) ** (1 / years) - 1
    return tot


def calendar_years(s: pd.Series) -> dict:
    """{year: {"r": return, "partial": bool}}; a first year that starts mid-year is partial,
    and so is the current year (to date)."""
    s = s.dropna()
    out = {}
    for y in range(s.index[0].year, s.index[-1].year + 1):
        part = s[s.index.year == y]
        prev = s[s.index.year < y]
        start = prev.iloc[-1] if len(prev) else part.iloc[0]
        out[str(y)] = {"r": r5(part.iloc[-1] / start - 1),
                       "partial": bool(not len(prev) or y == s.index[-1].year)}
    return out


def stats(s: pd.Series, last: pd.Timestamp) -> dict:
    s = s.dropna()
    start = s.index[0]
    r = s.pct_change().dropna()
    years = (s.index[-1] - start).days / 365.25
    year_end = s.loc[:f"{last.year - 1}-12-31"]
    return {
        "start": start.strftime("%Y-%m-%d"),
        "years": round(years, 1),
        "cagr": r5((s.iloc[-1] / s.iloc[0]) ** (1 / years) - 1),
        "total": r5(s.iloc[-1] / s.iloc[0] - 1),
        "ytd": r5(s.iloc[-1] / year_end.iloc[-1] - 1) if len(year_end) else None,
        "m3": r5(window_return(s, last - pd.DateOffset(months=3))),
        "y1": r5(window_return(s, last - pd.DateOffset(years=1))),
        "y3": r5(window_return(s, last - pd.DateOffset(years=3), annualize=True)),
        "y5": r5(window_return(s, last - pd.DateOffset(years=5), annualize=True)),
        "max_dd": r5((s / s.cummax() - 1).min()),
        "vol": r5(r.std() * np.sqrt(252)),
        "sharpe": r5(r.mean() / r.std() * np.sqrt(252)),
    }


def main():
    sel = json.loads((DATA / "selection.json").read_text())
    top = sel["top_holdings"]
    books = bt.load_books(top, all_funds=True)
    raw_close, _ = bt.price_matrix()
    px = prices.load_all(column="adj_close")
    sessions = px["SPY"].index[px["SPY"].index >= "2013-06-01"]
    raw = pd.DataFrame({c: s.reindex(sessions) for c, s in px.items()})
    ff = raw.ffill()
    last = sessions[-1]

    series, meta = {}, []
    for f in sel["funds"]:
        nav = clone(f["id"], books, raw, ff)
        series[f["id"]] = nav
        meta.append({"id": f["id"], "label": f["label"], "kind": "fund", "description": f.get("description", "")})
    for b in sel["benchmarks"]:
        series[b["code"]] = ff[b["code"]].dropna()
        meta.append({"id": b["code"], "label": b["label"], "kind": "benchmark"})

    first = min(s.index[0] for s in series.values())
    idx = sessions[sessions >= first]
    table = {}
    for m in meta:
        s = series[m["id"]]
        table[m["id"]] = stats(s, last)
    fund_starts = [pd.Timestamp(table[f["id"]]["start"]) for f in sel["funds"]]
    common = max(fund_starts)
    oldest = min(fund_starts)
    long_ids = [f["id"] for f in sel["funds"] if pd.Timestamp(table[f["id"]]["start"]) <= oldest + pd.Timedelta(days=31)]
    for m in meta:
        s = series[m["id"]]
        table[m["id"]]["since_common"] = r5(window_return(s, common))
        table[m["id"]]["since_common_cagr"] = r5(window_return(s, common, annualize=True))
        table[m["id"]]["since_oldest_cagr"] = r5(window_return(s, oldest, annualize=True))
        # indices start with the oldest manager, so their first year covers the same months
        table[m["id"]]["years_ret"] = calendar_years(s if m["kind"] == "fund" else s.loc[oldest:])

    # current positions of each manager
    names = pd.read_csv(DATA / "books.csv", usecols=["cusip", "issuer"], dtype=str).drop_duplicates("cusip", keep="last")
    cmap = pd.read_csv(DATA / "code_map.csv", dtype=str).dropna(subset=["code"])
    code_name = dict(zip(cmap["code"], cmap["cusip"].map(dict(zip(names["cusip"], names["issuer"])))))
    positions = {}
    for f in sel["funds"]:
        rebals = sorted(r for ff_, r in books if ff_ == f["id"])
        if not rebals:
            continue
        r = rebals[-1]
        w = books[(f["id"], r)]
        since = ff.loc[last, w.index] / raw.loc[r, w.index] - 1
        cur = w * (1 + since)
        positions[f["id"]] = {
            "bought": r.strftime("%Y-%m-%d"),
            "since": r5(float((w * since).sum())),
            "rows": sorted(({"code": c, "name": code_name.get(c) or "", "weight": r5(w[c]),
                             "now": r5(cur[c] / cur.sum()), "ret": r5(since[c])} for c in w.index),
                           key=lambda x: -x["weight"]),
        }

    today = datetime.now(NY).date()
    nxt = next(bk.rebalance_date(q) for q in bk.quarter_ends(date(2020, 1, 1), today + timedelta(days=200))
               if bk.rebalance_date(q) > last.date())
    out = {
        "generated_at": datetime.now(NY).strftime("%Y-%m-%d %H:%M"),
        "last_session": last.strftime("%Y-%m-%d"),
        "top_holdings": top,
        "common_start": common.strftime("%Y-%m-%d"),
        "oldest_start": oldest.strftime("%Y-%m-%d"),
        "long_ids": long_ids,
        "next_purchase": nxt.isoformat(),
        "series_meta": meta,
        "dates": [d.strftime("%Y-%m-%d") for d in idx],
        "series": {k: [r5(x) for x in s.reindex(idx)] for k, s in series.items()},
        "table": table,
        "positions": positions,
    }
    DOCS.mkdir(exist_ok=True)
    (DOCS / "data.json").write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")))
    print(f"docs/data.json: {len(idx)} sessions to {last.date()}, common start {common.date()}, "
          f"long history: {long_ids}")


if __name__ == "__main__":
    main()
