# finq-13f

Backtest et suivi quotidien d'une stratégie qui copie les positions 13F des gestionnaires les mieux classés. C'est une réplication de l'étude Tradytics *Can copying hedge fund holdings beat the market?* (2016–2026).

**Page web : https://paullaurendeau.github.io/finq-13f/** (publiée avec GitHub Pages à partir du dossier `docs/`).

## Ce que montre le site

Les courbes de rendement de gestionnaires choisis (`data/selection.json`), chacun copié séparément, comparés au S&P 500 (SPY) et au Nasdaq-100 (QQQ) :

- **Règle :** les 10 plus grosses positions de chaque 13F (sans options), pondérées par la valeur déclarée.
- **Achat :** à la clôture de la séance qui suit la date limite de dépôt (fin de trimestre + 45 jours).
- **Détention :** jusqu'au dépôt suivant. Dividendes inclus, sans frais.

Pour changer la liste, modifiez `data/selection.json`. Les gestionnaires hors des 49 de l'étude Tradytics sont déclarés dans `data/extra_funds.json`.

Le moteur de backtest de l'étude Tradytics (`src/backtest.py`) reste dans le dépôt, mais n'est plus affiché.

## Données

| Donnée | Source | Fichier |
| --- | --- | --- |
| Formulaires 13F | SEC EDGAR | `data/filings.csv`, `data/raw/*.json.gz` |
| CUSIP → symbole de l'époque | Fichiers SEC des défauts de livraison | `data/cusip_symbols.csv` |
| Positions par gestionnaire et par trimestre | calculé | `data/books.csv` |
| Symbole → code de prix | EODHD (ISIN), puis Yahoo | `data/code_map.csv` |
| Prix historiques | EODHD | `data/prices/hist/*.parquet` |
| Prix quotidiens | Yahoo Finance (EODHD tant que la clé est valide) | `data/prices/live/*.csv` |

## Automatisation

- **Historique complet** (`.github/workflows/historique.yml`) : lancement manuel depuis l'onglet *Actions*. Il télécharge l'historique des prix depuis EODHD ; il faut donc le faire pendant que l'abonnement est actif.
- **Mise à jour quotidienne** (`.github/workflows/quotidien.yml`) : chaque jour de bourse après la clôture. Elle intègre les nouveaux 13F, ajoute les prix du jour, rééquilibre le portefeuille aux dates prévues et republie le site.

Secrets requis (*Settings → Secrets and variables → Actions*) :
- `SEC_USER_AGENT` : un nom et une adresse courriel ; la SEC exige un contact.
- `EODHD_API_KEY` : clé EODHD. Facultative après le téléchargement de l'historique.

## Exécution locale

```sh
pip install -r requirements.txt
export SEC_USER_AGENT="Nom courriel@domaine"
export EODHD_API_KEY="..."   # facultatif
scripts/pipeline.sh
```

## Limites

- Les 13F ne montrent que les positions longues américaines, publiées jusqu'à 45 jours après la fin du trimestre.
- Les gestionnaires ont été choisis en 2026, d'où un biais du survivant.
- Les correspondances de symboles et les sources de prix diffèrent de celles de l'étude ; les résultats ne seront pas identiques.
- Portefeuille fictif à des fins de recherche ; ce n'est pas un conseil financier.
