# Provenance des fixtures

Ces fixtures proviennent de `datas/outputs/app_aggregated.csv`.

- `aggregated_record.json` : ligne `SK_ID_CURR = 102592`.
- `aggregated_batch.json` : lignes `SK_ID_CURR = 102592` et `SK_ID_CURR = 109064`.

Ces deux lignes reprennent les vraies valeurs des 326 colonnes nécessaires à l'API. Dans les données sources, leur colonne `PREV_DAYS_LAST_DUE_1ST_VERSION_MAX` contient la valeur sentinelle `365243`, interprétée comme une valeur manquante par le prétraitement. Pour disposer de fixtures de réussite, cette seule valeur est remplacée par `-1499`, valeur réelle provenant de la ligne `SK_ID_CURR = 100001` de la même colonne. Toutes les autres valeurs sont inchangées.
