"""Download Form 13F filings for the study's managers from SEC EDGAR.

Step 1 (index):   data/filings.csv  — one row per 13F-HR / 13F-HR/A filing.
Step 2 (holdings): data/raw/<accession>.json.gz — parsed information table + cover info.
"""
import gzip
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests
from lxml import etree

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
UA = os.environ.get("SEC_USER_AGENT", "").strip()
if "@" not in UA:
    raise SystemExit("Set SEC_USER_AGENT to 'Name email@domain' (the SEC requires a contact).")
MIN_PERIOD = "2013-06-30"  # XML information tables start with 2013 Q2 filings
FORMS = {"13F-HR", "13F-HR/A"}

_session = requests.Session()
_session.headers.update({"User-Agent": UA, "Accept-Encoding": "gzip, deflate"})
_lock = threading.Lock()
_last = [0.0]


def get(url: str, *, as_json: bool = False):
    """GET with SEC fair-access throttling (<= ~8 req/s) and retries."""
    for attempt in range(6):
        with _lock:
            wait = _last[0] + 0.125 - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            _last[0] = time.monotonic()
        try:
            r = _session.get(url, timeout=30)
        except requests.RequestException:
            time.sleep(2 ** attempt)
            continue
        if r.status_code == 200:
            return r.json() if as_json else r.content
        if r.status_code == 404:
            return None
        time.sleep(2 ** attempt + 1)
    raise RuntimeError(f"Failed after retries: {url}")


def list_filings(funds: list[dict]) -> pd.DataFrame:
    rows = []
    for fund in funds:
        for cik in fund["ciks"]:
            sub = get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json", as_json=True)
            if sub is None:
                print(f"  ! no submissions for {fund['id']} CIK {cik}", file=sys.stderr)
                continue
            blocks = [sub["filings"]["recent"]]
            for extra in sub["filings"].get("files", []):
                blocks.append(get(f"https://data.sec.gov/submissions/{extra['name']}", as_json=True))
            n = 0
            for b in blocks:
                for i, form in enumerate(b["form"]):
                    if form not in FORMS:
                        continue
                    period = b["reportDate"][i]
                    if not period or period < MIN_PERIOD:
                        continue
                    rows.append({
                        "fund_id": fund["id"], "cik": cik, "form": form,
                        "accession": b["accessionNumber"][i], "period": period,
                        "filing_date": b["filingDate"][i],
                        "accepted": b["acceptanceDateTime"][i],
                        "primary_doc": b["primaryDocument"][i],
                    })
                    n += 1
            print(f"  {fund['id']:32} CIK {cik:>8}: {n} filings")
    df = pd.DataFrame(rows).drop_duplicates("accession").sort_values(["fund_id", "period", "accepted"])
    return df


def _text(node, path):
    found = node.xpath(path)
    return found[0].strip() if found and isinstance(found[0], str) else None


def parse_filing(row: dict) -> dict:
    cik, acc = row["cik"], row["accession"]
    base = f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc.replace('-', '')}"
    index = get(f"{base}/index.json", as_json=True)
    if index is None:
        return {"accession": acc, "error": "no index"}
    xmls = [it["name"] for it in index["directory"]["item"] if it["name"].lower().endswith(".xml")]
    primary = next((x for x in xmls if x.lower() == "primary_doc.xml"), None)
    out = {"accession": acc, "amendment_type": None, "is_amendment": False,
           "table_value_total": None, "holdings": []}

    if primary:
        tree = etree.fromstring(get(f"{base}/{primary}"))
        out["is_amendment"] = (_text(tree, "//*[local-name()='isAmendment']/text()") or "").lower() == "true"
        out["amendment_type"] = _text(tree, "//*[local-name()='amendmentType']/text()")
        tot = _text(tree, "//*[local-name()='tableValueTotal']/text()")
        out["table_value_total"] = float(tot) if tot else None
        out["report_type"] = _text(tree, "//*[local-name()='reportType']/text()")

    table_names = [x for x in xmls if x != primary]
    for name in table_names:
        content = get(f"{base}/{name}")
        try:
            tree = etree.fromstring(content)
        except etree.XMLSyntaxError:
            continue
        infos = tree.xpath("//*[local-name()='infoTable']")
        if not infos:
            continue
        for it in infos:
            def t(tag):
                return _text(it, f".//*[local-name()='{tag}']/text()")
            out["holdings"].append({
                "issuer": t("nameOfIssuer"), "class": t("titleOfClass"),
                "cusip": (t("cusip") or "").upper(),
                "value": float(t("value") or 0),
                "shares": float(t("sshPrnamt") or 0), "shares_type": t("sshPrnamtType"),
                "put_call": t("putCall"),
            })
        out["table_file"] = name
        break
    return out


def download_holdings(filings: pd.DataFrame, workers: int = 6) -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    todo = [r for r in filings.to_dict("records") if not (RAW / f"{r['accession']}.json.gz").exists()]
    print(f"{len(todo)} filings to download")

    def job(r):
        try:
            res = parse_filing(r)
        except Exception as e:  # keep going; report at the end
            res = {"accession": r["accession"], "error": repr(e)}
        if "error" not in res:  # failed downloads are retried on the next run
            with gzip.open(RAW / f"{r['accession']}.json.gz", "wt") as fh:
                json.dump(res, fh)
        else:
            print(f"  ! {r['accession']}: {res['error']}", file=sys.stderr)
        return res

    done = 0
    with ThreadPoolExecutor(workers) as ex:
        for res in ex.map(job, todo):
            done += 1
            if done % 100 == 0:
                print(f"  {done}/{len(todo)}", flush=True)


if __name__ == "__main__":
    # the study's 49 managers, plus managers followed individually (not in the strategy)
    funds = json.loads((DATA / "funds.json").read_text())
    extra = DATA / "extra_funds.json"
    if extra.exists():
        funds += json.loads(extra.read_text())
    step = sys.argv[1] if len(sys.argv) > 1 else "all"
    if step in ("index", "all"):
        df = list_filings(funds)
        df.to_csv(DATA / "filings.csv", index=False)
        print(f"{len(df)} filings indexed")
    if step in ("holdings", "all"):
        download_holdings(pd.read_csv(DATA / "filings.csv"))
