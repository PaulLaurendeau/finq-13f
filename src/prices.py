"""Daily prices for every stock the strategy can hold, plus SPY.

Store
  data/code_map.csv             cusip + point-in-time symbol -> price code (EODHD/Yahoo style)
  data/prices/hist/<YYYY>.parquet   history from EODHD (split-adjusted close, total-return close)
  data/prices/live/<YYYY-MM>.csv    daily additions (Yahoo Finance, or EODHD while a key is set)
  data/prices/adjust.csv        split factors found after the history was stored

Columns everywhere: code, date, close (split-adjusted, no dividends), adj_close (total return).

Commands
  python src/prices.py history   # EODHD: map codes and download full histories (needs EODHD_API_KEY)
  python src/prices.py update    # append the latest sessions for the active universe
"""
from __future__ import annotations

import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PRICES = DATA / "prices"
HIST, LIVE = PRICES / "hist", PRICES / "live"
ADJUST = PRICES / "adjust.csv"
CODE_MAP = DATA / "code_map.csv"
START = "2013-06-01"
BENCH = "SPY"
EOD = "https://eodhd.com/api"


# ----------------------------------------------------------------------------- EODHD
class EodhdError(RuntimeError):
    pass


def _key() -> str:
    key = os.environ.get("EODHD_API_KEY", "").strip()
    if not key:
        raise EodhdError("EODHD_API_KEY is not set.")
    return key


def eodhd_available() -> bool:
    """True if a key is set and EODHD accepts it (the subscription may have ended)."""
    try:
        return bool(eod_get("eod/SPY.US", **{"from": (date.today() - timedelta(days=10)).isoformat()}))
    except EodhdError as e:
        print(f"EODHD unavailable: {e}")
        return False


def eod_get(path: str, **params):
    params = {"api_token": _key(), "fmt": "json", **params}
    for attempt in range(5):
        try:
            r = requests.get(f"{EOD}/{path}", params=params, timeout=60)
        except requests.RequestException:
            time.sleep(2 ** attempt)
            continue
        if r.status_code == 200:
            return r.json()
        if r.status_code == 404:
            return None
        if r.status_code in (401, 402, 403):
            raise EodhdError(f"EODHD refused the request ({r.status_code}): key or plan.")
        time.sleep(2 ** attempt + 1)
    return None


def eod_history(code: str, start: str = START) -> pd.DataFrame:
    """Split-adjusted close (no dividends) and total-return close for CODE.US."""
    rows = eod_get(f"eod/{code}.US", **{"from": start}) or []
    if not rows:
        return pd.DataFrame(columns=["code", "date", "close", "adj_close"])
    df = pd.DataFrame(rows)[["date", "close", "adjusted_close"]].rename(columns={"adjusted_close": "adj_close"})
    df["date"] = pd.to_datetime(df["date"])
    splits = eod_get(f"splits/{code}.US", **{"from": start}) or []
    for s in splits:
        num, den = (float(x) for x in s["split"].split("/"))
        if num > 0 and den > 0:
            df.loc[df["date"] < pd.Timestamp(s["date"]), "close"] /= num / den
    df.insert(0, "code", code)
    return df[(df["close"] > 0)].dropna(subset=["close"])


def symbol_list() -> pd.DataFrame:
    frames = []
    for delisted in (0, 1):
        rows = eod_get("exchange-symbol-list/US", delisted=delisted) or []
        df = pd.DataFrame(rows)
        if not df.empty:
            df["delisted"] = bool(delisted)
            frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    out["Code"] = out["Code"].astype(str)
    out["isin9"] = out["Isin"].fillna("").str[2:11].str.upper()
    return out


def _words(name: str) -> set[str]:
    stop = {"INC", "CORP", "CO", "LTD", "PLC", "THE", "GROUP", "HLDGS", "HOLDINGS", "CL", "A", "B", "C",
            "NEW", "COM", "SA", "NV", "AG", "LP", "ADR", "SPONSORED", "ORD", "SHS", "TR", "TRUST", "&", "OF"}
    return {w for w in re.findall(r"[A-Z0-9]+", (name or "").upper()) if w not in stop and len(w) > 1}


def build_code_map(needed: pd.DataFrame, symbols: pd.DataFrame, workers: int = 6) -> pd.DataFrame:
    """Pick the price code for each (cusip, point-in-time symbol).

    Candidates: EODHD codes whose ISIN contains the CUSIP, plus the point-in-time symbol.
    Each candidate's history is downloaded; the one with closes on the most of the
    rebalance dates where the position is needed wins (ISIN matches win ties).
    """
    by_isin = symbols[symbols["isin9"] != ""].groupby("isin9")["Code"].apply(list).to_dict()
    names = dict(zip(symbols["Code"], symbols["Name"]))
    rebal = pd.read_csv(DATA / "books.csv", usecols=["rebalance_date"])["rebalance_date"].unique()
    rebal = pd.to_datetime(pd.Series(rebal)).sort_values()

    cands: dict[tuple, list[tuple[str, str]]] = {}
    for r in needed.itertuples():
        c = [(code.replace(".", "-"), "isin") for code in by_isin.get(r.cusip, [])]
        if r.ticker not in [x for x, _ in c]:
            c.append((r.ticker, "symbol"))
        cands[(r.cusip, r.ticker)] = c

    codes = sorted({code for c in cands.values() for code, _ in c} | {BENCH})
    have = set(load_all(codes_only=True))
    todo = [c for c in codes if c not in have]
    print(f"{len(codes)} candidate codes, {len(todo)} to download")
    HIST.mkdir(parents=True, exist_ok=True)
    got: list[pd.DataFrame] = []

    def job(code):
        try:
            return eod_history(code)
        except Exception as e:  # keep going
            print(f"  ! {code}: {e!r}", file=sys.stderr)
            return None

    with ThreadPoolExecutor(workers) as ex:
        for i, df in enumerate(ex.map(job, todo), 1):
            if df is not None and len(df):
                got.append(df)
            if i % 250 == 0:
                print(f"  {i}/{len(todo)}", flush=True)
    if got:
        write_hist(pd.concat(got, ignore_index=True))
    load_all.cache_clear()
    px = load_all()

    rows = []
    for r in needed.itertuples():
        window = rebal[(rebal >= pd.Timestamp(r.first_needed)) & (rebal <= pd.Timestamp(r.last_needed))]
        best = None
        for code, how in cands[(r.cusip, r.ticker)]:
            s = px.get(code)
            if s is None or s.empty:
                continue
            cover = int(s.index.isin(window).sum())
            name_ok = bool(_words(r.issuer) & _words(names.get(code, ""))) if how == "symbol" else True
            key = (cover, how == "isin", name_ok)
            if best is None or key > best[0]:
                best = (key, code, how, name_ok, cover)
        if best:
            rows.append({"cusip": r.cusip, "ticker": r.ticker, "code": best[1], "source": best[2],
                         "name_ok": best[3], "dates_covered": best[4], "dates_needed": len(window),
                         "issuer": r.issuer, "eodhd_name": names.get(best[1])})
        else:
            rows.append({"cusip": r.cusip, "ticker": r.ticker, "code": None, "source": "none",
                         "name_ok": False, "dates_covered": 0, "dates_needed": len(window),
                         "issuer": r.issuer, "eodhd_name": None})
    return pd.DataFrame(rows)


def write_hist(df: pd.DataFrame) -> None:
    """Merge new rows into the yearly parquet files."""
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    for year, part in df.groupby(df["date"].dt.year):
        path = HIST / f"{year}.parquet"
        if path.exists():
            part = pd.concat([pd.read_parquet(path), part]).drop_duplicates(["code", "date"], keep="last")
        part = part.sort_values(["code", "date"])
        part["close"] = part["close"].astype("float32")
        part["adj_close"] = part["adj_close"].astype("float32")
        part.to_parquet(path, index=False, compression="zstd")


# ----------------------------------------------------------------------------- cleaning
UP_DOWN = np.log(1.8)      # a jump this large, undone later, is a data episode
BREAK = np.log(4.0)        # +300 % or -75 % in one session: treated as a data break


def clean(close: pd.Series, adj: pd.Series) -> tuple[pd.Series, pd.Series, list[dict]]:
    """Repair obvious data errors in one stock's history; returns the repairs made.

    * Terminal crash: trailing closes below 25 % of the prior 20-session median
      (merger or delisting artefacts) are dropped.
    * Episodes: a jump of +80 % or more later undone by a matching drop (within
      500 sessions, net move under 20 %) is removed at both ends.
    * Breaks: any remaining one-session move of +300 % / -75 % or more is set to 0 %.
    Prices are rebuilt backward from the latest close, so current prices stay exact.
    """
    repairs = []
    c = close.dropna()
    a = adj.reindex(c.index)
    while len(c) > 25 and c.iloc[-1] < 0.25 * c.iloc[-21:-1].median():
        repairs.append({"date": c.index[-1].date(), "kind": "terminal", "move": float(c.iloc[-1] / c.iloc[-2] - 1)})
        c, a = c.iloc[:-1], a.iloc[:-1]
    if len(c) < 3:
        return c, a, repairs
    lr = np.log(c / c.shift(1)).fillna(0.0).values
    flag = np.zeros(len(lr), dtype=bool)
    big = np.where(np.abs(lr) > UP_DOWN)[0]
    used = set()
    for i in big:
        if i in used:
            continue
        for j in big[big > i]:
            if j - i > 500:
                break
            if j not in used and np.sign(lr[j]) != np.sign(lr[i]) and abs(lr[i] + lr[j]) < 0.2:
                flag[i] = flag[j] = True
                used |= {i, j}
                repairs += [{"date": c.index[k].date(), "kind": "episode", "move": float(np.expm1(lr[k]))} for k in (i, j)]
                break
    for i in np.where((np.abs(lr) > BREAK) & ~flag)[0]:
        flag[i] = True
        repairs.append({"date": c.index[i].date(), "kind": "break", "move": float(np.expm1(lr[i]))})
    if flag.any():
        fix = np.where(flag, lr, 0.0)
        # scale everything before each flagged session by that session's move
        factor = np.exp(np.concatenate([np.cumsum(fix[::-1])[::-1][1:], [0.0]]))
        c = c * factor
        a = a * factor
    return c, a, repairs


# ----------------------------------------------------------------------------- loading
@lru_cache(maxsize=2)
def load_all(codes_only: bool = False, column: str = "close"):
    """{code: Series(date -> price)}; live rows override history; late split factors applied."""
    frames = [pd.read_parquet(p) for p in sorted(HIST.glob("*.parquet"))]
    frames += [pd.read_csv(p, parse_dates=["date"]) for p in sorted(LIVE.glob("*.csv"))]
    if not frames:
        return {} if not codes_only else []
    df = pd.concat(frames, ignore_index=True)
    if codes_only:
        return sorted(df["code"].unique())
    df = df.drop_duplicates(["code", "date"], keep="last").sort_values(["code", "date"])
    if ADJUST.exists():
        adj = pd.read_csv(ADJUST, parse_dates=["before"])
        for a in adj.itertuples():
            m = (df["code"] == a.code) & (df["date"] < a.before)
            df.loc[m, "close"] /= a.factor
            df.loc[m, "adj_close"] /= a.factor
    out, log = {}, []
    for code, g in df.groupby("code"):
        g = g.set_index("date")
        c, a, rep = clean(g["close"].astype(float), g["adj_close"].astype(float))
        out[code] = c if column == "close" else a
        log += [{"code": code, **r} for r in rep]
    if column == "close" and log:
        pd.DataFrame(log).to_csv(PRICES / "repairs.csv", index=False)
    return out


# ----------------------------------------------------------------------------- daily update
def active_codes() -> list[str]:
    """Codes needed for the next rebalance and the current holdings: every book of the last
    9 quarters (8-quarter lookback + current) plus SPY."""
    books = pd.read_csv(DATA / "books.csv", usecols=["quarter_end", "cusip", "rank"], dtype={"cusip": str})
    recent = sorted(books["quarter_end"].unique())[-9:]
    cus = set(books[books["quarter_end"].isin(recent) & (books["rank"] <= 25)]["cusip"])
    cmap = pd.read_csv(CODE_MAP, dtype=str)
    return sorted(set(cmap[cmap["cusip"].isin(cus)]["code"].dropna()) | {BENCH, "QQQ"})


def fetch_recent_yahoo(codes: list[str], days: int = 10) -> pd.DataFrame:
    return yahoo_history(codes, (date.today() - timedelta(days=days)).isoformat())


def yahoo_history(codes: list[str], start: str) -> pd.DataFrame:
    """Same columns as eod_history, from Yahoo Finance (Close is split-adjusted)."""
    import yfinance as yf
    out = []
    for i in range(0, len(codes), 100):
        chunk = codes[i:i + 100]
        data = yf.download(chunk, start=start, auto_adjust=False, progress=False,
                           group_by="ticker", threads=True)
        for code in chunk:
            try:
                sub = (data[code] if len(chunk) > 1 else data)[["Close", "Adj Close"]].dropna()
            except KeyError:
                continue
            if len(sub):
                out.append(pd.DataFrame({"code": code, "date": pd.to_datetime(sub.index).normalize(),
                                         "close": sub["Close"].values, "adj_close": sub["Adj Close"].values}))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["code", "date", "close", "adj_close"])


def fetch_recent_eodhd(codes: list[str], days: int = 10) -> pd.DataFrame:
    start = (date.today() - timedelta(days=days)).isoformat()
    frames = [eod_history(c, start) for c in codes]
    frames = [f for f in frames if len(f)]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def update(source: str | None = None) -> None:
    codes = active_codes()
    source = source or ("eodhd" if eodhd_available() else "yahoo")
    print(f"updating {len(codes)} codes from {source}")
    fresh = fetch_recent_eodhd(codes) if source == "eodhd" else fetch_recent_yahoo(codes)
    if fresh.empty and source == "eodhd":
        fresh = fetch_recent_yahoo(codes)
    if fresh.empty:
        sys.exit("No prices received.")
    stored = load_all()
    # A split after storage shows up as a constant ratio on the overlapping dates.
    factors = []
    for code, g in fresh.groupby("code"):
        s = stored.get(code)
        if s is None:
            continue
        ov = g.set_index("date")["close"]
        common = ov.index.intersection(s.index)
        if len(common) == 0:
            continue
        ratio = float((s.loc[common] / ov.loc[common]).median())
        if abs(ratio - 1) > 0.03:
            factors.append({"code": code, "before": g["date"].min().date(), "factor": ratio})
    if factors:
        f = pd.DataFrame(factors)
        print("split factors:\n" + f.to_string(index=False))
        if ADJUST.exists():
            f = pd.concat([pd.read_csv(ADJUST), f])
        f.to_csv(ADJUST, index=False)
    LIVE.mkdir(parents=True, exist_ok=True)
    fresh["date"] = pd.to_datetime(fresh["date"])
    for ym, part in fresh.groupby(fresh["date"].dt.strftime("%Y-%m")):
        path = LIVE / f"{ym}.csv"
        if path.exists():
            part = pd.concat([pd.read_csv(path, parse_dates=["date"]), part])
        part = part.drop_duplicates(["code", "date"], keep="last").sort_values(["code", "date"])
        part["date"] = part["date"].dt.strftime("%Y-%m-%d")
        part.round(6).to_csv(path, index=False)
    print(f"{len(fresh)} rows, latest session {fresh['date'].max().date()}")


# ----------------------------------------------------------------------------- history
def history() -> None:
    sys.path.insert(0, str(Path(__file__).parent))
    import tickers
    books = pd.read_csv(DATA / "books.csv", dtype={"cusip": str}, parse_dates=["rebalance_date"])
    books = books[books["rank"] <= 25].copy()
    books["ticker"] = [tickers.resolve(c, d)[0] for c, d in zip(books["cusip"], books["rebalance_date"])]
    needed = (books.dropna(subset=["ticker"])
              .groupby(["cusip", "ticker"], as_index=False)
              .agg(issuer=("issuer", "last"), first_needed=("rebalance_date", "min"),
                   last_needed=("rebalance_date", "max")))
    # a position is held until the next rebalance: extend the window by one quarter
    needed["last_needed"] = needed["last_needed"] + pd.Timedelta(days=100)
    use_eodhd = eodhd_available()
    if CODE_MAP.exists():  # only new (cusip, ticker) pairs
        done = pd.read_csv(CODE_MAP, dtype=str)
        done = done[done["code"].notna()]
        if use_eodhd:  # remap what Yahoo filled in while EODHD was unavailable
            done = done[done["source"] != "yahoo_symbol"]
        needed = needed.merge(done[["cusip", "ticker"]], how="left", indicator=True)
        needed = needed[needed["_merge"] == "left_only"].drop(columns="_merge")
    print(f"{len(needed)} (cusip, symbol) pairs to map")
    if needed.empty:
        return
    if use_eodhd:
        cmap = build_code_map(needed, symbol_list())
    else:
        # After the EODHD subscription: new positions get their history from Yahoo,
        # under the symbol they trade under now (from the rebalance they are needed).
        print("EODHD unavailable: new histories from Yahoo Finance")
        codes = sorted(set(needed["ticker"]) | ({BENCH} - set(load_all(codes_only=True))))
        start = (needed["first_needed"].min() - pd.Timedelta(days=10)).date().isoformat()
        got = yahoo_history(codes, start)
        if len(got):
            HIST.mkdir(parents=True, exist_ok=True)
            write_hist(got)
        have = set(got["code"]) if len(got) else set()
        cmap = needed.assign(code=[t if t in have else None for t in needed["ticker"]],
                             source="yahoo_symbol", name_ok=None, dates_covered=None, dates_needed=None,
                             eodhd_name=None)[["cusip", "ticker", "code", "source", "name_ok",
                                               "dates_covered", "dates_needed", "issuer", "eodhd_name"]]
    if CODE_MAP.exists():
        old = pd.read_csv(CODE_MAP, dtype=str)
        cmap = pd.concat([old[old["code"].notna()], cmap]).drop_duplicates(["cusip", "ticker"], keep="last")
    cmap.to_csv(CODE_MAP, index=False)
    bad = cmap[cmap["code"].isna()]
    print(f"mapped {cmap['code'].notna().sum()} / {len(cmap)}; unmapped {len(bad)}; "
          f"name mismatches {(~cmap['name_ok'].astype(str).eq('True')).sum()}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "update"
    {"history": history, "update": update}[cmd]()
