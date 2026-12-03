"""Run the main backtest, the variants and the controls; write docs/data.json for the site."""
from __future__ import annotations

import json
import sys
from dataclasses import asdict, replace
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import backtest as bt  # noqa: E402
import books as bk  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA, DOCS = ROOT / "data", ROOT / "docs"
NY = ZoneInfo("America/New_York")
MAIN = bt.Config()


def r4(x):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return None
    return round(float(x), 5)


def clean(d: dict) -> dict:
    return {k: r4(v) if isinstance(v, (float, np.floating)) else v for k, v in d.items()}


def series_payload(nav: pd.Series, spy: pd.Series) -> dict:
    dd = nav / nav.cummax() - 1
    dds = spy / spy.cummax() - 1
    return {"dates": [d.strftime("%Y-%m-%d") for d in nav.index],
            "nav": [r4(x) for x in nav / nav.iloc[0]],
            "spy": [r4(x) for x in spy / spy.iloc[0]],
            "dd": [r4(x) for x in dd], "dd_spy": [r4(x) for x in dds]}


def period_table(nav, spy, rebals):
    rows = []
    bounds = [r for r in rebals if r >= nav.index[0]] + [nav.index[-1]]
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b <= a:
            continue
        rows.append({"start": a.strftime("%Y-%m-%d"), "end": b.strftime("%Y-%m-%d"),
                     "strategy": r4(nav[b] / nav[a] - 1), "spy": r4(spy[b] / spy[a] - 1)})
    return rows


def main():
    funds = {f["id"]: f["name"] for f in json.loads((DATA / "funds.json").read_text())}
    books_csv = pd.read_csv(DATA / "books.csv", dtype={"cusip": str}, parse_dates=["rebalance_date"])
    cmap = pd.read_csv(DATA / "code_map.csv", dtype=str)
    issuer = books_csv.drop_duplicates("cusip", keep="last").set_index("cusip")["issuer"]
    cm = cmap.dropna(subset=["code"]).drop_duplicates("code", keep="last")
    names = dict(zip(cm["code"], cm["cusip"].map(issuer).fillna("")))
    raw, ff = bt.price_matrix()
    last = ff.index[-1]

    res = bt.run(MAIN)
    nav, spy = res.nav, res.spy
    m, ms = bt.metrics(nav, spy), bt.metrics(spy)
    lo, hi = bt.bootstrap_sharpe(nav)
    m["sharpe_ci"] = [r4(lo), r4(hi)]

    # sub-periods and recent quarters
    rebals = sorted(res.targets["rebalance_date"].unique())
    def sub(a, b):
        n, s = nav.loc[a:b], spy.loc[a:b]
        return {"strategy": r4(bt.metrics(n)["annual_return"]), "spy": r4(bt.metrics(s)["annual_return"])}
    subperiods = {"jusqu_a_2021": sub(None, "2021-12-31"), "depuis_2022": sub("2022-01-01", None)}
    for q in (8, 16):
        if len(rebals) > q:
            a = rebals[-q]
            subperiods[f"{q}_derniers_trimestres"] = sub(a, None)
    year_start = nav.loc[:f"{last.year - 1}-12-31"].index[-1] if (nav.index.year < last.year).any() else nav.index[0]
    ytd = {"strategy": r4(nav[last] / nav[year_start] - 1), "spy": r4(spy[last] / spy[year_start] - 1)}

    # current portfolio
    r_last = rebals[-1]
    tgt = res.targets[res.targets["rebalance_date"] == r_last].set_index("code")["weight"]
    since = ff.loc[last, tgt.index] / raw.loc[r_last, tgt.index] - 1
    cur_val = tgt * (1 + since)
    cur_w = cur_val / cur_val.sum()
    books = bt.load_books(MAIN.top_holdings)
    sel = res.selections[res.selections["rebalance_date"] == r_last]
    held_by = {c: [funds.get(f, f) for f in sel["fund"] if c in books[(f, r_last)].index] for c in tgt.index}
    holdings = sorted(({"code": c, "name": names.get(c, ""), "target_weight": r4(tgt[c]),
                        "current_weight": r4(cur_w[c]), "return_since_rebalance": r4(since[c]),
                        "last_close": r4(ff.at[last, c]), "funds": held_by[c]} for c in tgt.index),
                      key=lambda x: -x["target_weight"])
    selected = [{"fund_id": f, "name": funds.get(f, f), "score": r4(s), "weight": r4(w)}
                for f, s, w in zip(sel["fund"], sel["score"], sel["fund_weight"])]

    # ranking of all managers at the last rebalance
    sc = bt.scores(MAIN.lookback, MAIN.top_holdings)
    ex = bt.excess_returns(MAIN.top_holdings)
    rank_all = sc.loc[r_last].dropna().sort_values(ascending=False)
    ranking = [{"fund_id": f, "name": funds.get(f, f), "score": r4(v),
                "has_book": (f, r_last) in books,
                "last_period_excess": r4(ex.loc[rebals[-2], f]) if len(rebals) > 1 else None}
               for f, v in rank_all.items()]

    # rebalance log
    log = []
    for r in rebals:
        s = res.selections[res.selections["rebalance_date"] == r]
        log.append({"date": r.strftime("%Y-%m-%d"), "turnover": r4(res.turnover.get(r, np.nan)),
                    "funds": [{"name": funds.get(f, f), "weight": r4(w), "score": r4(x)}
                              for f, w, x in zip(s["fund"], s["fund_weight"], s["score"])],
                    "n_stocks": int((res.targets["rebalance_date"] == r).sum())})

    # next rebalance
    today = datetime.now(NY).date()
    next_rebal = None
    for q in bk.quarter_ends(date(2016, 1, 1), today + timedelta(days=200)):
        if bk.rebalance_date(q) > r_last.date():
            next_rebal = {"quarter_end": q.isoformat(), "date": bk.rebalance_date(q).isoformat()}
            break

    # variants (same dates, same fees)
    variants = []
    for lb in (4, 8):
        for k in (5, 10):
            for wt in ("score", "equal"):
                for side in ("long", "long_short"):
                    cfg = replace(MAIN, lookback=lb, top_funds=k, weighting=wt, side=side)
                    rr = bt.run(cfg)
                    mm = bt.metrics(rr.nav, rr.spy)
                    variants.append({"lookback": lb, "top_funds": k, "weighting": wt, "side": side,
                                     **clean({x: mm[x] for x in ("annual_return", "max_drawdown", "sharpe", "beta")})})
    short = bt.run(replace(MAIN, side="short"))
    ls = bt.run(replace(MAIN, side="long_short"))

    # controls
    rand = bt.run_random(MAIN, n=200)
    rand_ret = np.array([bt.metrics(n)["annual_return"] for n in rand])
    cons = bt.run_consensus(MAIN)
    eq = bt.run(replace(MAIN, weighting="equal"))
    controls = [
        {"name": "Classement, poids selon le score (règle principale)", "annual_return": r4(m["annual_return"]),
         "max_drawdown": r4(m["max_drawdown"])},
        {"name": "Classement, poids égaux", **clean({k: bt.metrics(eq.nav)[k] for k in ("annual_return", "max_drawdown")})},
        {"name": "Consensus 13F (20 titres les plus détenus, poids égaux)",
         **clean({k: bt.metrics(cons)[k] for k in ("annual_return", "max_drawdown")})},
        {"name": "5 fonds tirés au hasard (médiane de 200 tirages)", "annual_return": r4(np.median(rand_ret)),
         "p05": r4(np.percentile(rand_ret, 5)), "p95": r4(np.percentile(rand_ret, 95)), "max_drawdown": None},
        {"name": "SPY", "annual_return": r4(ms["annual_return"]), "max_drawdown": r4(ms["max_drawdown"])},
    ]
    fees = []
    for bps in (0, 10, 25, 50):
        fees.append({"bps": bps,
                     "long": r4(bt.metrics(bt.run(replace(MAIN, fee_bps=bps)).nav)["annual_return"]),
                     "long_short": r4(bt.metrics(bt.run(replace(MAIN, fee_bps=bps, side="long_short")).nav)["annual_return"])})

    # 13F data freshness
    filings = pd.read_csv(DATA / "filings.csv")
    out = {
        "generated_at": datetime.now(NY).strftime("%Y-%m-%d %H:%M"),
        "last_session": last.strftime("%Y-%m-%d"),
        "start": nav.index[0].strftime("%Y-%m-%d"),
        "live_since": "2026-12-02",
        "config": {k: (v.isoformat() if isinstance(v, date) else v) for k, v in asdict(MAIN).items()},
        "metrics": {"strategy": clean(m), "spy": clean(ms),
                    "long_short": clean(bt.metrics(ls.nav, ls.spy)), "short": clean(bt.metrics(short.nav, short.spy))},
        "ytd": ytd, "subperiods": subperiods,
        "series": series_payload(nav, spy),
        "series_long_short": [r4(x) for x in ls.nav.reindex(nav.index) / ls.nav.iloc[0]],
        "periods": period_table(nav, spy, rebals),
        "current": {"rebalance_date": r_last.strftime("%Y-%m-%d"), "selected": selected, "holdings": holdings,
                    "return_since_rebalance": {"strategy": r4(nav[last] / nav[r_last] - 1),
                                               "spy": r4(spy[last] / spy[r_last] - 1)}},
        "next_rebalance": next_rebal,
        "ranking": ranking,
        "rebalances": log[::-1],
        "variants": variants, "controls": controls, "fees": fees,
        "data": {"filings": int(len(filings)), "latest_filing": str(filings["filing_date"].max()),
                 "funds": len(funds), "codes": int(raw.shape[1])},
    }
    DOCS.mkdir(exist_ok=True)
    (DOCS / "data.json").write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")))
    print(f"docs/data.json written: {nav.index[0].date()} -> {last.date()}, "
          f"{m['annual_return']:.1%}/yr vs SPY {ms['annual_return']:.1%}")


if __name__ == "__main__":
    main()
