"""Build each manager's 13F book as known at each rebalance date (study rules).

Output: data/books.csv — fund_id, quarter_end, rebalance_date, cik, accession(s),
        book_value_usd (all non-option positions), rank, cusip, issuer, value_usd
        for the top-N positions by reported value (N = TOP_HOLDINGS_MAX).
Ticker mapping and the "has a close on the rebalance date" filter are applied later,
in the backtest, so the top-N cut here keeps a margin (TOP_HOLDINGS_MAX = 40).
"""
import gzip
import json
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pandas_market_calendars as mcal

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
NY = ZoneInfo("America/New_York")
TOP_HOLDINGS_MAX = 40
VALUE_IN_DOLLARS_FROM = date(2023, 1, 3)  # SEC switched 13F values from $000s to $

_sessions = mcal.get_calendar("NYSE").valid_days("2013-01-01", "2028-12-31").date


def next_session_on_or_after(d: date) -> date:
    return next(s for s in _sessions if s >= d)


def rebalance_date(quarter_end: date) -> date:
    """Quarter end + 45 days -> next session if closed -> trade at the close of the session after."""
    signal = next_session_on_or_after(quarter_end + timedelta(days=45))
    return next(s for s in _sessions if s > signal)


def quarter_ends(start: date, end: date) -> list[date]:
    out, y, q = [], start.year, (start.month - 1) // 3 + 1
    while True:
        m = 3 * q
        qe = (pd.Timestamp(y, m, 1) + pd.offsets.MonthEnd(0)).date()
        if qe > end:
            return out
        if qe >= start:
            out.append(qe)
        q += 1
        if q == 5:
            y, q = y + 1, 1


def load_filing(acc: str, filing_date: date) -> dict:
    """Load a parsed filing with values in dollars.

    The SEC switched 13F values from $ thousands to $ for filings from 2023-01-03,
    but many filers switched early or late. The implied price per share tells the
    units apart: a median below $1 per share means the values are in thousands.
    """
    with gzip.open(DATA / "raw" / f"{acc}.json.gz", "rt") as fh:
        d = json.load(fh)
    ratios = sorted(h["value"] / h["shares"] for h in d.get("holdings", [])
                    if h["shares_type"] == "SH" and h["shares"] > 0 and h["value"] > 0)
    if ratios:
        mult = 1000.0 if ratios[len(ratios) // 2] < 1.0 else 1.0
    else:
        mult = 1.0 if filing_date >= VALUE_IN_DOLLARS_FROM else 1000.0
    d["value_multiplier"] = mult
    for h in d.get("holdings", []):
        h["cusip"] = h["cusip"].strip().zfill(9)  # some filers drop leading zeros
    for h in d.get("holdings", []):
        h["value_usd"] = h["value"] * mult
    return d


def book_for(filings: pd.DataFrame, rebal: date) -> tuple[list[str], list[dict]] | None:
    """Holdings for one CIK and one quarter, as filed before the rebalance date.

    The latest original/restatement filed before the rebalance is the base; later
    'NEW HOLDINGS' amendments (also filed before the rebalance) are added to it.
    """
    known = filings[filings["accepted_ny"].dt.date < rebal].sort_values("accepted")
    if known.empty:
        return None
    docs = [(r, load_filing(r.accession, r.filing_date_d)) for r in known.itertuples()
            if (DATA / "raw" / f"{r.accession}.json.gz").exists()]
    docs = [(r, d) for r, d in docs if "error" not in d]
    if not docs:
        return None
    def is_addition(d):
        return (d.get("amendment_type") or "").upper().startswith("NEW HOLDINGS")

    bases = [i for i, (_, d) in enumerate(docs) if not is_addition(d) and d["holdings"]]
    base_i = bases[-1] if bases else 0
    used = [docs[base_i]] + [(r, d) for r, d in docs[base_i + 1:] if is_addition(d)]
    holdings = [h for _, d in used for h in d["holdings"]]
    book_for.last_accepted = max(r.accepted_ny for r, _ in used)
    return [r.accession for r, _ in used], holdings


def build() -> pd.DataFrame:
    filings = pd.read_csv(DATA / "filings.csv")
    filings["accepted_ny"] = pd.to_datetime(filings["accepted"], utc=True).dt.tz_convert(NY)
    filings["filing_date_d"] = pd.to_datetime(filings["filing_date"]).dt.date
    filings["period_d"] = pd.to_datetime(filings["period"]).dt.date
    today = datetime.now(NY).date()
    rows = []
    for qe in quarter_ends(date(2013, 6, 30), today):
        rebal0 = rebalance_date(qe)
        next_rebal = rebalance_date((pd.Timestamp(qe) + pd.offsets.QuarterEnd(1)).date())
        for fund_id, ff in filings[filings["period_d"] == qe].groupby("fund_id"):
            best = None
            # A filing made after the deadline is bought at the close of the first session
            # after it was filed, provided that comes before the next quarter's purchase.
            for rebal in (rebal0, "late"):
              if best is not None:
                  break
              for cik, fc in ff.groupby("cik"):
                if rebal == "late":
                    res = book_for(fc, next_rebal)
                    if res is None:
                        continue
                    when = next(x for x in _sessions if x > book_for.last_accepted.date())
                    if when >= next_rebal:
                        continue
                else:
                    when = rebal
                    res = book_for(fc, rebal)
                if res is None:
                    continue
                accs, holdings = res
                eq = pd.DataFrame([h for h in holdings if not h["put_call"] and h["shares_type"] != "PRN"
                                   and h["value_usd"] > 0])
                if eq.empty:
                    continue
                total = eq["value_usd"].sum()
                if best is None or total > best[2]:
                    best = (cik, accs, total, eq, when)
            if best is None:
                continue
            cik, accs, total, eq, rebal = best
            agg = (eq.groupby("cusip", as_index=False)
                     .agg(issuer=("issuer", "first"), cls=("class", "first"),
                          value_usd=("value_usd", "sum"), shares=("shares", "sum"))
                     .sort_values(["value_usd", "cusip"], ascending=[False, True])
                     .head(TOP_HOLDINGS_MAX))
            agg.insert(0, "rank", range(1, len(agg) + 1))
            for c, v in (("fund_id", fund_id), ("quarter_end", qe), ("rebalance_date", rebal),
                         ("cik", cik), ("accessions", "|".join(accs)), ("book_value_usd", total)):
                agg[c] = v
            rows.append(agg)
    cols = ["fund_id", "quarter_end", "rebalance_date", "cik", "accessions", "book_value_usd",
            "rank", "cusip", "issuer", "cls", "value_usd", "shares"]
    return pd.concat(rows)[cols]


if __name__ == "__main__":
    books = build()
    books.to_csv(DATA / "books.csv", index=False)
    print(books.groupby("quarter_end")["fund_id"].nunique().to_string())
    print(f"{len(books)} rows, {books['cusip'].nunique()} distinct CUSIPs")
