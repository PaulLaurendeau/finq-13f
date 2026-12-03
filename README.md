# finq-13f

Backtest et suivi quotidien d'une stratégie qui copie les positions 13F des gestionnaires les mieux classés. C'est une réplication de l'étude Tradytics *Can copying hedge fund holdings beat the market?* (2016–2026).

Le tableau de bord est publié avec GitHub Pages à partir du dossier `docs/`.

## La stratégie

- **Univers :** 49 gestionnaires qui déposent un formulaire 13F (`data/funds.json`).
- **Rééquilibrage :** à la clôture de la séance qui suit la date limite de dépôt (fin de trimestre + 45 jours).
- **Note :** pour chaque gestionnaire, rendement excédentaire moyen sur SPY de ses 20 plus grosses positions publiées, sur les 4 derniers trimestres.
- **Portefeuille :** les 5 gestionnaires les mieux notés, pondérés selon leur score. Les titres détenus en commun sont additionnés.
- **Frais :** 10 points de base sur les montants échangés. Rendements de prix, sans les dividendes.

Les variantes (8 trimestres, 10 fonds, poids égaux, long-short) et les portefeuilles témoins (fonds tirés au hasard, consensus 13F) sont calculés à chaque mise à jour.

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
