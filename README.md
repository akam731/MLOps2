# API de scoring — MLOps 2

Ce dépôt expose une API FastAPI avec une route de santé et deux routes de prédiction. Le modèle est chargé à la première prédiction, puis la même instance reste en mémoire pour les requêtes suivantes du processus.

Une interface Gradio autonome est également disponible pour tester localement le modèle sans appeler FastAPI et sans utiliser de clé API.

## Roadmap

- [ ] Étape 1 : Mettez en place le contrôle de version et le dépôt.
- [ ] Étape 2 : Déployez le modèle via une API et automatisez avec CI/CD.
- [ ] Étape 3 : Implémentez le stockage et l'analyse des données de production.
- [ ] Étape 4 : Analysez et optimisez les performances du modèle.
- [ ] Étape 5 : Réalisez la documentation.

## Prérequis

- Python 3.14 (version sélectionnée par `.python-version`)
- [uv](https://docs.astral.sh/uv/)

## Téléchargement des données

Les fichiers de données sont trop volumineux pour être inclus dans ce dépôt.

Ils peuvent être téléchargés depuis le lien suivant :

[Télécharger le jeu de données](https://s3-eu-west-1.amazonaws.com/static.oc-static.com/prod/courses/files/Parcours_data_scientist/Projet+-+Impl%C3%A9menter+un+mod%C3%A8le+de+scoring/Projet+Mise+en+prod+-+home-credit-default-risk.zip)

Après téléchargement, décompressez l'archive et placez les fichiers CSV dans le dossier suivant :

```text
datas/
```

## Installer les dépendances

Depuis la racine du dépôt :

```shell
uv sync
```

## Lancer l’API

Définissez d'abord la clé interne utilisée par les routes de prédiction :

```powershell
$env:INTERNAL_API_KEY = "votre-cle-secrete"
```

```shell
uv run uvicorn app:app --reload
```

Les routes disponibles sont :

- `GET /health` : vérifie la santé de l'API sans authentification ;
- `POST /ask` : reçoit un client agrégé et retourne une prédiction ;
- `POST /ask/batch` : reçoit une liste non vide de clients agrégés et retourne une prédiction par client.

Les deux routes de prédiction attendent la clé dans l'en-tête HTTP `X-API-Key`. Elles refusent les champs manquants, les valeurs nulles, `NaN`, les valeurs infinies et les types incorrects avec une réponse HTTP `422`.

Le fichier `tests/test_api.http` contient des requêtes prêtes à lancer avec les vraies données agrégées documentées dans `tests/fixtures`. Remplacez sa variable `apiKey` par la valeur de `INTERNAL_API_KEY`.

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

## Lancer l'API après les tests

```shell
uv run uvicorn app:app --reload
```
