# API de scoring - MLOps 2

Ce dépôt expose une API FastAPI avec une route de santé et deux routes de prédiction. Le modèle est chargé à la première prédiction, puis la même instance reste en mémoire pour les requêtes suivantes du processus.

Une interface Gradio autonome est également disponible pour tester localement le modèle sans appeler FastAPI et sans utiliser de clé API.


## API de démo (Render)

Instance publique pour tester l’API sans installation locale.

| Élément | Valeur |
| --- | --- |
| Base URL | https://mlops2-k3fx.onrender.com |
| Documentation | https://mlops2-k3fx.onrender.com/docs |
| Clé API de démo | `demo-mlops2-2026` |

Pour `/ask` et `/ask/batch`, envoyez la clé dans l’en-tête HTTP `X-API-Key` (valeur ci-dessus).

> **Démo live sur [Render](https://render.com)**  
> L’hébergement gratuit met le service en veille après une période d’inactivité. Au premier accès, le réveil peut prendre une à deux minutes.

## Roadmap

- [X] Étape 1 : Mettez en place le contrôle de version et le dépôt.
- [X] Étape 2 : Déployez le modèle via une API et automatisez avec CI/CD.
- [X] Étape 3 : Implémentez le stockage et l'analyse des données de production.
- [X] Étape 4 : Analysez et optimisez les performances du modèle.
- [X] Étape 5 : Réalisez la documentation.

## Prérequis

- Python 3.14 (version sélectionnée par `.python-version`)
- [uv](https://docs.astral.sh/uv/)

## Installer les dépendances

Depuis la racine du dépôt :

```shell
uv sync
```

## Variable d'environement

Créé le fichier `.env` à la racine du projet.
Copier le fichier `.env.exemple` et renseigner `INTERNAL_API_KEY` et `DATABASE_URL` (URL PostgreSQL « Session pooler » de Supabase, port 5432). Le fichier `.env` est ignoré par Git. Sur Render, ajouter séparément ces deux variables dans **Environment** : le fichier local n'est pas envoyé au service.

## Lancer l’API

```shell
uv run uvicorn app:app --reload
```

Les routes disponibles sont :

- `GET /health` : vérifie la santé de l'API sans authentification ;
- `POST /ask` : reçoit un client agrégé et retourne une prédiction ;
- `POST /ask/batch` : reçoit une liste non vide de clients agrégés et retourne une prédiction par client.

Les deux routes de prédiction attendent la clé dans l'en-tête HTTP `X-API-Key`. Elles refusent les champs manquants, les valeurs nulles, `NaN`, les valeurs infinies et les types incorrects avec une réponse HTTP `422`.

Le fichier `tests/test_api.http` contient des requêtes prêtes à lancer avec `tests/fixtures/unique.json`, `batch.json` et `batch_2.json` (15 lignes, dont 10 prédictions `1` et 5 prédictions `0`). Leur provenance est documentée dans `tests/fixtures/README.md`. Remplacez sa variable `apiKey` par la valeur de `INTERNAL_API_KEY`.

## Schéma du pipeline

Le pipeline reçoit les données depuis l'API FastAPI, les valide avec Pydantic, puis applique les étapes de prétraitement avant de transmettre les variables préparées au modèle LightGBM. La prédiction et sa probabilité sont ensuite renvoyées à l'utilisateur par l'API.

![Schéma du pipeline de prétraitement et de prédiction](doc/schema_pipeline.png)

## Lancer les tests

```shell
uv run pytest
```

La commande échoue automatiquement si la couverture totale est inférieure à 90 %.

Le rapport est disponible dans `tests/htmlcov/index.html` après l'exécution des tests.

### Voir le rapport HTML de couverture

```shell
start .\tests\htmlcov\index.html
```

## Lancer l'interface Gradio locale

Gradio utilise directement le même modèle et le même prétraitement que FastAPI. Il accepte un objet JSON ou un fichier JSON/CSV pour une prédiction simple, ainsi qu'une liste JSON ou un fichier JSON/CSV pour un batch.

```shell
uv run python gradio_app.py
```

L'interface est ensuite disponible sur `http://127.0.0.1:7860`. Elle fonctionne indépendamment de FastAPI et ne nécessite pas `INTERNAL_API_KEY`.

## Conteneur Docker

L'image Docker embarque l'API FastAPI, le code du modèle (`model/`, y compris `model.joblib`), la collecte PostgreSQL (`monitoring/`), les requêtes SQL (`sql/`) et les dépendances de production. Les outils d'analyse restent locaux.

### Construire l'image

Depuis la racine du dépôt :

```shell
docker build -t mlops2-api .
```

### Lancer le conteneur

```shell
docker run --rm -p 8000:8000 --env-file .env mlops2-api
```

L'API écoute sur le port **8000** du conteneur, exposé sur `http://localhost:8000`.

## Stockage des appels et des prédictions

L'API enregistre uniquement les appels `POST /ask` et `POST /ask/batch` dans PostgreSQL lorsque `DATABASE_URL` est configurée, y compris leurs erreurs. Les routes `/health` et `/docs` ne sont pas enregistrées. Le script d'initialisation crée les trois tables sans effacer les lignes existantes :

```shell
uv run python -m scripts.init_db
```

### Schéma de la base de données

La base utilise trois tables reliées : `input` conserve les données uniques envoyées à l'API, `log` décrit chaque requête et son temps d'exécution, et `output` enregistre chaque classe prédite avec son score.

![Schéma des tables input, output et log](doc/schema_bdd.png)

| Table | Contenu |
| --- | --- |
| `input` | Une ligne par JSON d'entrée validé distinct, dans `datas` (`JSONB`) |
| `output` | Une ligne par prédictionl, reliée à `input` et à `log`. |
| `log` | Une ligne par appel à l'api |

## Analyser le monitoring et le data drift

```shell
uv run python -m scripts.analyze_drift --reference data/reference_data.csv --days 7
```

La commande génère `reports/monitoring_drift.html`, on peux le consulter avec cette commande : 

```shell
start reports/monitoring_drift.html
```

## Benchmark et optimisation

Le notebook [`monitoring/benchmark.ipynb`](monitoring/benchmark.ipynb) mesure le prétraitement, l'inférence, le p50, le p95, le CPU, la mémoire et le débit pour plusieurs tailles de batch. Il utilise directement `cProfile` pour identifier les fonctions les plus coûteuses.

L'optimisation du prétraitement réduit le temps total d'environ 80 % pour les batchs de 5 à 50 clients, sans modifier les 364 variables, les classes ou les probabilités. Les mesures, la méthode et la justification de la configuration finale sont présentées dans [`doc/optimization_report.md`](doc/optimization_report.md).
