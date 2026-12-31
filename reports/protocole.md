# Protocole P1 (fixé avant les résultats)

- Découpage chronologique 70 / 15 / 15 selon TransactionDT ; test utilisé une seule fois, à la fin.
- Métrique principale : AUC précision-rappel (modèle aléatoire : environ 0,035).
- Secondaires : AUC-ROC, rappel à 1 % et 5 % d'alertes, score de Brier, courbe de calibration.
- Hyperparamètres et seuils choisis sur la validation uniquement.
- Encodages, agrégats et prétraitements calculés sur le passé (train) uniquement.
- 3 graines pour le boosting et les réseaux, intervalles par bootstrap, même budget d'essais par modèle.
- Dérive : performances par tranche de deux semaines (validation, puis test à la fin).
- Limite : le retard de confirmation des fraudes n'est pas simulé (aucun intervalle entre les périodes).