"""Backtest of the 13F manager-ranking strategy (rules of the Tradytics study).

Rules (long-only main rule)
  * Rebalance at the close of the session after (quarter end + 45 days, next session).
  * Manager book: the top N positions by reported value; drop those without a price
    code or a close on the rebalance date; weights = reported value / sum.
  * Book return over a holding period = buy-and-hold from one rebalance close to the
    next; a stock that stops trading keeps its last close. Excess = book - SPY.
  * Score = mean excess over the last L completed periods, with at least
    max(2, L // 2) observations.
  * Select the top K scores among managers with a usable current book; weight by
    positive score (or equally); net overlapping stocks; fees on dollars traded.
  * The short side (tested separately) takes the bottom K scores.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, replace
from datetime import date
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import prices  # noqa: E402
import tickers  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
BENCH = "SPY"


@dataclass(frozen=True)
class Config:
    lookback: int = 4
    top_funds: int = 5
    top_holdings: int = 20
    weighting: str = "score"       # "score" or "equal"
    fee_bps: float = 10.0
    side: str = "long"             # "long", "short", "long_short"
    start: date = date(2016, 8, 16)


# ----------------------------------------------------------------------------- data
@lru_cache(maxsize=1)
def price_matrix() -> tuple[pd.DataFrame, pd.DataFrame]:
    """(raw, ffill): sessions x codes. raw has NaN where a stock did not trade;
    ffill keeps the last close after a stock stops trading."""
    px = prices.load_all()
    spy = px[BENCH]
    sessions = spy.index[spy.index >= "2013-06-01"]
    raw = pd.DataFrame({c: s.reindex(sessions) for c, s in px.items()})
    return raw, raw.ffill()


def study_funds() -> set[str]:
    import json
    return {f["id"] for f in json.loads((DATA / "funds.json").read_text())}


@lru_cache(maxsize=8)
def load_books(top_holdings: int = 20, all_funds: bool = False) -> dict:
    """{(fund_id, rebalance_date): pd.Series(code -> weight)}.

    By default only the study's 49 managers (the strategy's universe); all_funds adds the
    managers in data/extra_funds.json, which are evaluated individually."""
    raw, _ = price_matrix()
    books = pd.read_csv(DATA / "books.csv", dtype={"cusip": str}, parse_dates=["rebalance_date"])
    if not all_funds:
        books = books[books["fund_id"].isin(study_funds())]
    books = books[books["rank"] <= top_holdings].copy()
    books["ticker"] = [tickers.resolve(c, d)[0] for c, d in zip(books["cusip"], books["rebalance_date"])]
    cmap = pd.read_csv(DATA / "code_map.csv", dtype=str)[["cusip", "ticker", "code"]].dropna()
    books = books.merge(cmap, on=["cusip", "ticker"], how="left")
    books = books[books["rebalance_date"].isin(raw.index) & books["code"].isin(raw.columns)]
    ri = raw.index.get_indexer(books["rebalance_date"])
    ci = raw.columns.get_indexer(books["code"])
    books = books[~np.isnan(raw.values[ri, ci])]  # needs a close on the rebalance date
    out = {}
    for (fund, rebal), g in books.groupby(["fund_id", "rebalance_date"]):
        w = g.groupby("code")["value_usd"].sum()
        out[(fund, rebal)] = w / w.sum()
    return out


def rebalance_dates(books: dict) -> list[pd.Timestamp]:
    return sorted({r for _, r in books})


@lru_cache(maxsize=4)
def excess_returns(top_holdings: int = 20) -> pd.DataFrame:
    """Excess return over SPY of each manager's book over each holding period
    (index = period start). The last period runs to the latest session."""
    raw, ff = price_matrix()
    books = load_books(top_holdings)
    rebals = rebalance_dates(books)
    ends = rebals[1:] + [raw.index[-1]]
    funds = sorted({f for f, _ in books})
    ex = pd.DataFrame(index=rebals, columns=funds, dtype=float)
    for a, b in zip(rebals, ends):
        if b <= a:
            continue
        spy = ff.at[b, BENCH] / raw.at[a, BENCH] - 1
        for f in funds:
            w = books.get((f, a))
            if w is not None:
                ret = float((w * (ff.loc[b, w.index] / raw.loc[a, w.index] - 1)).sum())
                ex.at[a, f] = ret - spy
    ex.attrs["complete"] = rebals[:-1]  # the last period is still running
    return ex


def scores(lookback: int, top_holdings: int = 20) -> pd.DataFrame:
    ex = excess_returns(top_holdings)
    rebals = list(ex.index)
    min_obs = max(2, lookback // 2)
    out = pd.DataFrame(index=rebals, columns=ex.columns, dtype=float)
    for k, r in enumerate(rebals):
        window = ex.iloc[max(0, k - lookback):k]  # periods completed by r
        if len(window):
            out.loc[r] = window.mean().where(window.notna().sum() >= min_obs)
    return out


# ----------------------------------------------------------------------------- selection
def select(books, score_row: pd.Series, r, cfg: Config, side: str) -> pd.DataFrame:
    s = score_row.dropna()
    s = s[[(f, r) in books for f in s.index]]
    if s.empty:
        return pd.DataFrame(columns=["fund", "score", "fund_weight"])
    df = s.rename("score").rename_axis("fund").reset_index()
    asc = side != "long"
    df = df.sort_values(["score", "fund"], ascending=[asc, True]).head(cfg.top_funds)
    raw = df["score"].clip(lower=0) if side == "long" else (-df["score"]).clip(lower=0)
    if cfg.weighting == "equal" or raw.sum() <= 0:
        df["fund_weight"] = 1 / len(df)
    else:
        df["fund_weight"] = (raw / raw.sum()).values
    return df.reset_index(drop=True)


def stock_weights(books, sel: pd.DataFrame, r) -> pd.Series:
    parts = [books[(f, r)] * w for f, w in zip(sel["fund"], sel["fund_weight"])]
    return pd.concat(parts).groupby(level=0).sum() if parts else pd.Series(dtype=float)


# ----------------------------------------------------------------------------- simulation
@dataclass
class Result:
    cfg: Config
    nav: pd.Series
    spy: pd.Series
    selections: pd.DataFrame
    targets: pd.DataFrame       # rebalance_date, code, weight (signed)
    turnover: pd.Series         # dollars traded / NAV at each rebalance


def simulate(targets: dict[pd.Timestamp, pd.Series], fee_bps: float) -> tuple[pd.Series, pd.Series]:
    """Daily NAV of a portfolio rebalanced to signed target weights at each date's close."""
    raw, ff = price_matrix()
    rebals = sorted(targets)
    days = ff.index[ff.index >= rebals[0]]
    nav = pd.Series(index=days, dtype=float)
    turnover = {}
    fee = fee_bps / 1e4
    shares = pd.Series(dtype=float)
    cash, value = 1.0, 1.0
    bounds = rebals + [days[-1] + pd.Timedelta(days=1)]
    for k, r in enumerate(rebals):
        p_now = ff.loc[r]
        value = cash + float((shares * p_now.reindex(shares.index)).sum())
        w = targets[r]
        new = (w * value / raw.loc[r, w.index]) if len(w) else pd.Series(dtype=float)
        idx = shares.index.union(new.index)
        traded = float((new.reindex(idx, fill_value=0) - shares.reindex(idx, fill_value=0)).abs()
                       .mul(p_now.reindex(idx)).sum())
        cost = traded * fee
        turnover[r] = traded / value if value else 0.0
        value -= cost
        shares = new * (value / (value + cost)) if len(new) else new
        cash = value - float((shares * p_now.reindex(shares.index)).sum())
        seg = days[(days >= r) & (days < bounds[k + 1])]
        if len(shares):
            nav.loc[seg] = cash + ff.loc[seg, shares.index].values @ shares.values
        else:
            nav.loc[seg] = cash
    return nav, pd.Series(turnover)


def run(cfg: Config = Config()) -> Result:
    books = load_books(cfg.top_holdings)
    sc = scores(cfg.lookback, cfg.top_holdings)
    rebals = [r for r in rebalance_dates(books) if r >= pd.Timestamp(cfg.start)]
    sides = ["long", "short"] if cfg.side == "long_short" else [cfg.side]
    targets, sels, trows = {}, [], []
    for r in rebals:
        tw = pd.Series(dtype=float)
        for side in sides:
            sel = select(books, sc.loc[r], r, cfg, side)
            if sel.empty:
                continue
            sw = stock_weights(books, sel, r) * (1 if side == "long" else -1)
            tw = tw.add(sw, fill_value=0)
            sels.append(sel.assign(rebalance_date=r, side=side))
        tw = tw[tw.abs() > 1e-12]
        targets[r] = tw
        trows += [{"rebalance_date": r, "code": c, "weight": w} for c, w in tw.items()]
    nav, turnover = simulate(targets, cfg.fee_bps)
    _, ff = price_matrix()
    spy = ff.loc[nav.index, BENCH] / ff.at[nav.index[0], BENCH]
    return Result(cfg, nav, spy, pd.concat(sels, ignore_index=True), pd.DataFrame(trows), turnover)


def run_random(cfg: Config = Config(), n: int = 200, seed: int = 7) -> list[pd.Series]:
    """Control: K managers drawn at random among the eligible ones, equal weights."""
    books = load_books(cfg.top_holdings)
    sc = scores(cfg.lookback, cfg.top_holdings)
    rebals = [r for r in rebalance_dates(books) if r >= pd.Timestamp(cfg.start)]
    rng = np.random.default_rng(seed)
    navs = []
    for _ in range(n):
        targets = {}
        for r in rebals:
            elig = [f for f in sc.loc[r].dropna().index if (f, r) in books]
            pick = rng.choice(elig, size=min(cfg.top_funds, len(elig)), replace=False)
            sel = pd.DataFrame({"fund": pick, "fund_weight": 1 / len(pick)})
            targets[r] = stock_weights(books, sel, r)
        navs.append(simulate(targets, cfg.fee_bps)[0])
    return navs


def run_consensus(cfg: Config = Config(), n_stocks: int = 20) -> pd.Series:
    """Control: the stocks held by the most managers (top-N books), equal weights."""
    books = load_books(cfg.top_holdings)
    rebals = [r for r in rebalance_dates(books) if r >= pd.Timestamp(cfg.start)]
    targets = {}
    for r in rebals:
        counts = pd.Series([c for (f, rr), w in books.items() if rr == r for c in w.index]).value_counts()
        top = counts.head(n_stocks).index
        targets[r] = pd.Series(1 / len(top), index=top)
    return simulate(targets, cfg.fee_bps)[0]


# ----------------------------------------------------------------------------- metrics
def metrics(nav: pd.Series, bench: pd.Series | None = None) -> dict:
    r = nav.pct_change().dropna()
    years = len(r) / 252
    out = {
        "annual_return": float(nav.iloc[-1] / nav.iloc[0]) ** (1 / years) - 1 if years > 0 else np.nan,
        "max_drawdown": float((nav / nav.cummax() - 1).min()),
        "sharpe": float(r.mean() / r.std() * np.sqrt(252)) if r.std() > 0 else np.nan,
        "volatility": float(r.std() * np.sqrt(252)),
        "total_return": float(nav.iloc[-1] / nav.iloc[0] - 1),
    }
    if bench is not None:
        b = bench.reindex(nav.index).pct_change().dropna()
        rr = r.reindex(b.index)
        beta = float(np.cov(rr, b)[0, 1] / b.var())
        resid = rr - beta * b
        out["beta"] = beta
        out["alpha_annual"] = float(resid.mean() * 252)
        out["alpha_t"] = float(resid.mean() / resid.std() * np.sqrt(len(resid)))
    return out


def bootstrap_sharpe(nav: pd.Series, n: int = 2000, block: int = 21, seed: int = 1) -> tuple[float, float]:
    r = nav.pct_change().dropna().values
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(len(r) / block))
    out = []
    for _ in range(n):
        starts = rng.integers(0, len(r) - block, nb)
        s = np.concatenate([r[i:i + block] for i in starts])[:len(r)]
        out.append(s.mean() / s.std() * np.sqrt(252))
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


if __name__ == "__main__":
    res = run(Config())
    m = metrics(res.nav, res.spy)
    print({k: round(v, 4) for k, v in m.items()})
    print({k: round(v, 4) for k, v in metrics(res.spy).items()})
