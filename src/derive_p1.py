"""P1 : dérive temporelle sur la validation (CPU ; le test n'est jamais évalué ici)."""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score


def find(name):
    return next(Path("/kaggle/input").rglob(name))


df = pd.read_csv(find("train_transaction.csv"), usecols=["TransactionID", "TransactionDT", "isFraud"])
df = df.sort_values(["TransactionDT", "TransactionID"]).reset_index(drop=True)
valid = df.iloc[int(len(df) * 0.70): int(len(df) * 0.85)]
y = valid.isFraud.to_numpy()
days = (valid.TransactionDT.to_numpy() - valid.TransactionDT.iloc[0]) / 86400

models = {"Rég. logistique": "logreg", "LightGBM": "lgbm", "MLP": "mlp", "FT-Transformer": "ft"}
preds = {k: np.atleast_2d(np.load(find(f"valid_pred_{v}.npy"))) for k, v in models.items()}
assert all(p.shape[1] == len(y) for p in preds.values()), "Fichiers .npy non alignés"

rng = np.random.default_rng(0)
rows = []
# 14 jours : prévu au protocole. 7 jours : analyse complémentaire. Le reste rejoint la dernière tranche.
for width, n in [(14, 2), (7, 4)]:
    part = np.minimum((days // width).astype(int), n - 1)
    for k in range(n):
        idx = np.flatnonzero(part == k)
        samples = [rng.choice(idx, len(idx)) for _ in range(200)]
        for name, p in preds.items():
            ap = np.mean([average_precision_score(y[idx], s[idx]) for s in p])
            boot = [np.mean([average_precision_score(y[i], s[i]) for s in p]) for i in samples]
            low, high = np.quantile(boot, [.025, .975])
            rows.append({"largeur_j": width, "tranche": k + 1, "modele": name, "n": len(idx),
                         "fraude": y[idx].mean(), "auprc": ap, "bas": low, "haut": high,
                         "gain": ap / y[idx].mean()})

res = pd.DataFrame(rows)
res.to_csv("derive_valid.csv", index=False)
print(res.round(3).to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, width in zip(axes, [14, 7]):
    for name, g in res[res.largeur_j == width].groupby("modele", sort=False):
        ax.errorbar(g.tranche, g.auprc, yerr=[g.auprc - g.bas, g.haut - g.auprc], marker="o", capsize=3, label=name)
    ax.set_title(f"Tranches de {width} jours")
    ax.set_xlabel("Tranche (ordre chronologique)")
    ax.set_xticks(sorted(res[res.largeur_j == width].tranche.unique()))
axes[0].set_ylabel("AUPRC (validation)")
axes[0].legend()
fig.tight_layout()
fig.savefig("derive_valid.png", dpi=150)