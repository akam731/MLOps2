# Rapport d'optimisation

## Objectif

L'objectif est de réduire le temps de réponse du modèle de scoring.

Les mesures ont été réalisées avec `monitoring/benchmark.ipynb`.

## Goulot d'étranglement initial

Pour un batch de 15 clients, la version initiale obtenait :

- prétraitement moyen : 242,00 ms ;
- inférence moyenne du modèle : 2,32 ms ;
- temps total moyen : 244,32 ms ;
- p95 : 268,79 ms.

Le prétraitement représentait environ 99 % du temps total. `cProfile` confirmait ce résultat avec 10,62 secondes cumulées dans `Preprocessing.transform` sur 20 appels. Les principales causes étaient les insertions de colonnes une par une, les conversions numériques répétées et les contrôles complets du DataFrame.

## Optimisations appliquées

- mémorisation du schéma one-hot attendu par le modèle ;
- création des colonnes one-hot dans un bloc NumPy unique ;
- regroupement des nouvelles colonnes avec `pd.concat` ;
- nettoyage groupé des valeurs infinies, `XNA` et dates sentinelles ;
- conversion limitée aux colonnes qui ne sont pas déjà numériques ;
- calcul groupé des neuf variables métier ;
- suppression d'un contrôle complet redondant des valeurs manquantes ;
- parcours limité aux lignes contenant effectivement une erreur.

Les validations des données manquantes, `NaN`, valeurs infinies, types incorrects et colonnes obligatoires restent actives.

## Résultats avant et après

| Batch | Moyenne initiale | Moyenne optimisée | Gain moyen | p95 initial | p95 optimisé | Gain p95 | Débit multiplié par |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 311,77 ms | 44,76 ms | 85,64 % | 501,69 ms | 49,53 ms | 90,13 % | 6,97 |
| 5 | 242,57 ms | 46,77 ms | 80,72 % | 277,79 ms | 53,97 ms | 80,57 % | 5,19 |
| 15 | 244,32 ms | 48,18 ms | 80,28 % | 268,79 ms | 52,69 ms | 80,40 % | 5,07 |
| 50 | 279,55 ms | 54,11 ms | 80,64 % | 299,86 ms | 61,23 ms | 79,58 % | 5,17 |

Pour un batch de 15 clients, le débit passe de 61,39 à 311,36 clients par seconde.

Le profil optimisé mesure 3,69 secondes cumulées dans `Preprocessing.transform` sur 20 appels, contre 10,62 secondes initialement. Les temps de `cProfile` contiennent le coût du profileur et servent principalement à classer les fonctions les plus coûteuses.

## Vérification des régressions

- les 364 variables sont strictement identiques à celles de la version initiale ;
- leur ordre et leurs types sont conservés ;
- les classes prédites sont strictement identiques ;
- les probabilités sont strictement identiques ;
- 92 tests automatisés réussissent ;
- `model/preprocessing.py` conserve une couverture de 100 % ;

## Configuration finale

La version finale conserve le modèle LightGBM chargé depuis Joblib. L'inférence seule prend environ 2 à 3 ms : une conversion ONNX ou l'utilisation d'un GPU ne ciblerait donc pas le principal goulot d'étranglement.

## Point restant

Le premier chargement du modèle prend environ 1,5 à 2 secondes. Ce coût concerne principalement le premier appel après un redémarrage ou un réveil de l'instance Render.

## Conclusion

L'optimisation retenue réduit le temps moyen du pipeline d'environ 80 % pour les batchs de 5 à 50 clients, sans aucune modification des prédictions.