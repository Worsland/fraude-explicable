"""Découpage chronologique 70/15/15 du fichier d'entraînement IEEE-CIS."""
from pathlib import Path
import pandas as pd


def chrono_split(df, train=0.70, valid=0.15):
    df = df.sort_values(["TransactionDT", "TransactionID"]).reset_index(drop=True)
    a = int(len(df) * train)
    b = int(len(df) * (train + valid))
    return df.iloc[:a], df.iloc[a:b], df.iloc[b:]


if __name__ == "__main__":
    path = next(Path("/kaggle/input").rglob("train_transaction.csv"))
    df = pd.read_csv(path, usecols=["TransactionID", "TransactionDT", "isFraud"])
    for name, part in zip(["train", "valid", "test"], chrono_split(df)):
        line = f"{name}: {len(part)} lignes, jours {part.TransactionDT.min()/86400:.0f}-{part.TransactionDT.max()/86400:.0f}"
        # On n'affiche pas le taux de fraude du test : il reste fermé jusqu'à la fin.
        if name != "test":
            line += f", fraude {part.isFraud.mean():.2%}"
        print(line)
