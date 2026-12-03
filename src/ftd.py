"""Point-in-time CUSIP -> ticker map from the SEC fails-to-deliver files.

The SEC publishes, twice a month, every security with settlement fails, with its
CUSIP and its symbol on that date. Over 2013-2026 this covers nearly every listed
US stock and ADR, including names that were later renamed, merged or delisted.

Output: data/cusip_symbols.csv — cusip, symbol, first_seen, last_seen, description
"""
import io
import os
import time
import zipfile
from datetime import date
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CACHE = DATA / "ftd"
UA = os.environ.get("SEC_USER_AGENT", "").strip()
if "@" not in UA:
    raise SystemExit("Set SEC_USER_AGENT to 'Name email@domain' (the SEC requires a contact).")


def periods(start=date(2013, 1, 1), end=None):
    end = end or date.today()
    y, m = start.year, start.month
    while (y, m) <= (end.year, end.month):
        for half in "ab":
            yield f"{y}{m:02d}{half}"
        m += 1
        if m == 13:
            y, m = y + 1, 1


LISTING = "https://www.sec.gov/data-research/sec-markets-data/fails-deliver-data"
_links: dict[str, str] = {}


def links() -> dict[str, str]:
    """{tag: url} from the SEC listing page (older files use other paths)."""
    if not _links:
        import re
        html = requests.get(LISTING, headers={"User-Agent": UA}, timeout=60).text
        for href in re.findall(r'href="([^"]*cnsfails(\d{6}[ab])\.zip)"', html):
            url, tag = href
            _links[tag] = url if url.startswith("http") else "https://www.sec.gov" + url
    return _links


def fetch(tag: str) -> pd.DataFrame | None:
    path = CACHE / f"{tag}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    url = links().get(tag)
    if url is None:
        return None
    for attempt in range(4):
        r = requests.get(url, headers={"User-Agent": UA}, timeout=60)
        if r.status_code in (200, 404):
            break
        time.sleep(2 + 3 * attempt)
    time.sleep(0.15)
    if r.status_code != 200:
        return None
    z = zipfile.ZipFile(io.BytesIO(r.content))
    raw = z.read(z.namelist()[0]).decode("latin1")
    df = pd.read_csv(io.StringIO(raw), sep="|", dtype=str, on_bad_lines="skip",
                     usecols=[0, 1, 2, 4], names=["date", "cusip", "symbol", "description"], header=0)
    df = df.dropna(subset=["cusip", "symbol"])
    df = df[df["date"].str.fullmatch(r"\d{8}", na=False)]
    df["cusip"] = df["cusip"].str.strip().str.upper()
    df["symbol"] = df["symbol"].str.strip().str.upper()
    df = (df.groupby(["cusip", "symbol"], as_index=False)
            .agg(first_seen=("date", "min"), last_seen=("date", "max"), description=("description", "first")))
    df.to_parquet(path)
    return df


DONE = DATA / "ftd_done.txt"
OUT = DATA / "cusip_symbols.csv"


def build() -> pd.DataFrame:
    """Add any fails-to-deliver files not processed yet to data/cusip_symbols.csv."""
    CACHE.mkdir(parents=True, exist_ok=True)
    done = set(DONE.read_text().split()) if DONE.exists() else set()
    frames, new_tags = [], []
    for tag in periods():
        if tag in done:
            continue
        df = fetch(tag)
        if df is not None:
            frames.append(df)
            new_tags.append(tag)
    if OUT.exists():
        old = pd.read_csv(OUT, dtype=str)
        for c in ("first_seen", "last_seen"):
            old[c] = old[c].str.replace("-", "")
        frames.append(old)
    allf = pd.concat(frames)
    out = (allf.groupby(["cusip", "symbol"], as_index=False)
               .agg(first_seen=("first_seen", "min"), last_seen=("last_seen", "max"),
                    description=("description", "last")))
    for c in ("first_seen", "last_seen"):
        out[c] = pd.to_datetime(out[c], format="%Y%m%d").dt.date
    DONE.write_text("\n".join(sorted(done | set(new_tags))) + "\n")
    print(f"{len(new_tags)} new fails-to-deliver files")
    return out.sort_values(["cusip", "first_seen"])


if __name__ == "__main__":
    m = build()
    m.to_csv(OUT, index=False)
    print(f"{len(m)} cusip/symbol pairs, {m['cusip'].nunique()} CUSIPs")
