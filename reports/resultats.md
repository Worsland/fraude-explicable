# P1 : résultats sur la validation (version 4)

Test non évalué.

| Métrique | Régression logistique | LightGBM (8 000 arbres max) | MLP embeddings | FT-Transformer |
| --- | --- | --- | --- | --- |
| AUPRC | 0,418 | 0,654 ± 0,013 | 0,531 ± 0,003 | 0,538 ± 0,014 |
| IC 95 % de l’AUPRC | 0,399 à 0,436 | 0,638 à 0,670 | 0,514 à 0,548 | 0,520 à 0,554 |
| AUC-ROC | 0,845 | 0,930 ± 0,001 | 0,870 ± 0,005 | 0,869 ± 0,004 |
| Brier | 0,025 | 0,020 | 0,022 | 0,022 |
| Rappel à 1 % d’alertes | 22,9 % | 27,7 % | 26,2 % | 26,6 % |
| Rappel à 5 % d’alertes | 48,3 % | 68,3 % | 58,0 % | 57,8 % |

## Notes
- Modèle aléatoire : AUPRC d'environ 0,034.
- Régression logistique : C = 0,1 ; non convergée en 200 itérations (lbfgs).
- LightGBM : num_leaves = 127 (bord de la grille), 3 951 arbres à la graine 0 ; moyenne ± écart-type sur 3 graines.
- Historique : avec 3 000 arbres au maximum, AUPRC = 0,649 ± 0,008.
- MLP : largeur 256, dropout 0,2 ; arrêt anticipé (meilleure époque 15 à la graine 0, maximum 40).
- FT-Transformer : d = 128, 2 couches ; 3 graines, aucune n’atteint les 20 époques.
- La validation sert au réglage, à l’arrêt anticipé et à ce tableau : les scores sont un peu optimistes. Le test tranchera.

## Dérive temporelle (AUPRC sur la validation)

| Modèle | Jours 1–14 | Jour 15 à la fin | Baisse relative |
|---|---|---|---|
| Régression logistique | 0,499 | 0,329 | 34 % |
| LightGBM | 0,737 | 0,562 | 24 % |
| MLP | 0,617 | 0,437 | 29 % |
| FT-Transformer | 0,617 | 0,452 | 27 % |

- Taux de fraude : 3,6 % puis 3,3 %. Il n'explique pas à lui seul la baisse (le rapport AUPRC / taux recule aussi).
- Analyse complémentaire par semaine, décidée après coup : baisse sur les semaines 1 à 3, puis stabilisation en semaine 4.
- Limite : une seule période de validation d'environ 31 jours.

## Explications de LightGBM (SHAP, 2 000 transactions par période)

- Entre graines : corrélation de rang (Spearman) 0,94 à 0,97 ; 18 ou 19 variables communes dans le top 20.
- Entre périodes : corrélation 0,996 à 0,997 ; 19 variables communes sur 20.
- Variables en tête : C13, TransactionAmt, P_emaildomain, card2, card1.

| Test de suppression (AUPRC, période 2) | Les plus importantes | Au hasard (moyenne de 3 tirages) |
|---|---|---|
| Aucune variable retirée | 0,562 | 0,562 |
| 10 variables retirées | 0,346 | 0,546 |
| 20 variables retirées | 0,320 | 0,535 |
| 50 variables retirées | 0,269 | 0,456 |

- Suppression = valeurs remplacées par « manquant », sans réentraînement.

## Explications du MLP (Integrated Gradients, 2 000 transactions par période)

- Entre graines : corrélation de rang 0,74 à 0,81 ; 10 à 15 variables communes dans le top 20.
- Entre périodes : corrélation 0,99 ; 19 variables communes sur 20.
- Variables en tête : P_emaildomain, card4, M6, C13, card6.
- 11 variables communes entre le top 20 du MLP et celui de LightGBM.
- Écart de complétude (contrôle du calcul) : environ 0,013.

| Test de suppression (AUPRC, période 2) | Les plus importantes | Au hasard (moyenne de 3 tirages) |
|---|---|---|
| Aucune variable retirée | 0,437 | 0,437 |
| 10 variables retirées | 0,284 | 0,429 |
| 20 variables retirées | 0,270 | 0,413 |
| 50 variables retirées | 0,285 | 0,377 |