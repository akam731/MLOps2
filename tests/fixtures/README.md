# Provenance des fixtures

`unique.json` et `batch.json` proviennent de `datas/outputs/app_aggregated.csv`.

- `unique.json` : ligne `SK_ID_CURR = 102592`.
- `batch.json` : lignes `SK_ID_CURR = 102592` et `SK_ID_CURR = 109064`.

Ces deux lignes reprennent les vraies valeurs des 326 colonnes nécessaires à l'API. Dans les données sources, leur colonne `PREV_DAYS_LAST_DUE_1ST_VERSION_MAX` contient la valeur sentinelle `365243`, interprétée comme une valeur manquante par le prétraitement. Pour disposer de fixtures de réussite, cette seule valeur est remplacée par `-1499`, valeur réelle provenant de la ligne `SK_ID_CURR = 100001` de la même colonne. Toutes les autres valeurs sont inchangées.

`batch_2.json` contient 15 lignes tirées de `data/reference_data.csv` (positions de fichier, à partir de zéro : `2, 4, 7, 8, 12, 15, 16, 17, 20, 27, 0, 1, 3, 5, 6`). Ce CSV contient les variables déjà prétraitées et n'a ni `TARGET` ni `SK_ID_CURR`. Les champs catégoriels ont été reconstruits à partir de leurs colonnes encodées et des identifiants fictifs `900000001 + position` ont été ajoutés pour obtenir des requêtes API valides. Une fois prétraitées par l'API, ces lignes retrouvent les 364 variables du CSV. Le modèle prédit `1` pour les 10 premières lignes et `0` pour les 5 dernières. Ces classes sont des **prédictions**, pas des valeurs réelles de `TARGET`.
