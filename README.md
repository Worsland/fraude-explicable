# Détection explicable de fraude

**Question :** les performances et les explications d'un modèle de fraude restent-elles stables dans le temps,
et le Deep Learning fait-il mieux que le gradient boosting ?

## Données
IEEE-CIS Fraud Detection (Kaggle). Les données ne sont **pas** incluses : accepter les règles de la compétition.
Conditions d'usage : à compléter.

Fichier `train_transaction.csv` : 590 540 lignes, 394 colonnes, 3,50 % de fraudes, environ 182 jours.

## Protocole
Découpage chronologique 70 / 15 / 15 selon `TransactionDT`. Le test n'est utilisé qu'une fois, à la fin.

## Lancer (dans un notebook Kaggle, depuis la racine du dépôt)
    python src/split.py
