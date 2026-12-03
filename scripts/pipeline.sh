#!/usr/bin/env bash
# Full refresh: 13F filings -> books -> prices -> backtest -> site data.
# Used by both GitHub Actions workflows; also runs locally with the same variables
# (SEC_USER_AGENT, and EODHD_API_KEY while the EODHD subscription is active).
set -euo pipefail
cd "$(dirname "$0")/.."

# The daily run needs the full history first (workflow "Historique complet").
if [[ "${1:-}" == "daily" && ! -f data/code_map.csv ]]; then
  echo "::notice::Lancez d'abord le flux « Historique complet ». Rien à faire pour l'instant."
  exit 0
fi

echo "::group::13F filings (SEC EDGAR)"
python src/edgar.py index
python src/edgar.py holdings
echo "::endgroup::"

echo "::group::CUSIP -> symbol (SEC fails-to-deliver files)"
python src/ftd.py
echo "::endgroup::"

echo "::group::Manager books by rebalance date"
python src/books.py > /dev/null
echo "::endgroup::"

echo "::group::Prices: new histories"
python src/prices.py history
echo "::endgroup::"

echo "::group::Prices: latest sessions"
python src/prices.py update
echo "::endgroup::"

echo "::group::Manager curves and site data"
python src/superinvestors.py
echo "::endgroup::"
