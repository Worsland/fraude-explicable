"""P1 : SHAP et stabilité pour LightGBM (CPU ; le test n'est jamais évalué ici)."""
from pathlib import Path
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def load():
    root = next(Path("/kaggle/input").rglob("train_transaction.csv")).parent
    df = pd.read_csv(root / "train_transaction.csv")
    df = df.merge(pd.read_csv(root / "train_identity.csv"), on="TransactionID", how="left")
    return df.sort_values(["TransactionDT", "TransactionID"]).reset_index(drop=True)


def recall_at(y, p, rate):
    top = np.argsort(-p)[: int(len(p) * rate)]
    return y[top].sum() / y.sum()


df = load()
a, b = int(len(df) * 0.70), int(len(df) * 0.85)
features = [c for c in df.columns if c not in ("TransactionID", "TransactionDT", "isFraud")]
for c in features:
    if not pd.api.types.is_numeric_dtype(df[c]):
        # catégories apprises sur le train uniquement
        df[c] = pd.Categorical(df[c], categories=df[c].iloc[:a].dropna().unique())
X_train, y_train = df[features].iloc[:a], df.isFraud.iloc[:a].to_numpy()
X_valid, y_valid = df[features].iloc[a:b], df.isFraud.iloc[a:b].to_numpy()


def train(num_leaves, seed):
    model = lgb.LGBMClassifier(
        n_estimators=8000, learning_rate=0.03, num_leaves=num_leaves, min_child_samples=100,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=seed,
        metric="None", verbosity=-1)
    model.fit(X_train, y_train, eval_set=[(X_valid, y_valid)],
              eval_metric=lambda y, p: ("auprc", average_precision_score(y, p), True),
              callbacks=[lgb.early_stopping(100, verbose=False)])
    return model


# Deux périodes de la validation, comme pour la dérive
dt = df.TransactionDT.iloc[a:b].to_numpy()
early = (dt - dt[0]) / 86400 < 14
rng = np.random.default_rng(0)
samples = {name: rng.choice(np.flatnonzero(mask), min(2000, mask.sum()), replace=False)
           for name, mask in [("p1", early), ("p2", ~early)]}

imp, models = {}, {}
for seed in [0, 1, 2]:
    models[seed] = train(127, seed)
    models[seed].booster_.save_model(f"lgbm_seed{seed}.txt")
    p = models[seed].predict_proba(X_valid)[:, 1]
    print(f"graine {seed}: AUPRC={average_precision_score(y_valid, p):.4f}", flush=True)
    for name, idx in samples.items():
        contrib = models[seed].predict_proba(X_valid.iloc[idx], pred_contrib=True)
        imp[f"g{seed}_{name}"] = np.abs(contrib[:, :-1]).mean(0)  # dernière colonne : biais
        print(f"  SHAP {name} terminé", flush=True)

imp = pd.DataFrame(imp, index=features)
imp.to_csv("shap_importance.csv")


def compare(u, v):
    common = len(set(imp[u].nlargest(20).index) & set(imp[v].nlargest(20).index))
    return f"Spearman={imp[u].corr(imp[v], method='spearman'):.3f}, top 20 commun={common}/20"


print("\nStabilité entre graines")
for name in ["p1", "p2"]:
    for i, j in [(0, 1), (0, 2), (1, 2)]:
        print(f"  {name}, graines {i}-{j}: {compare(f'g{i}_{name}', f'g{j}_{name}')}")
print("Stabilité entre périodes")
for seed in [0, 1, 2]:
    print(f"  graine {seed}: {compare(f'g{seed}_p1', f'g{seed}_p2')}")

mean_imp = imp.mean(axis=1).sort_values(ascending=False)
print("\nTop 20 des variables (moyenne |SHAP|)")
print(mean_imp.head(20).round(4).to_string())

# Test de suppression : classement appris sur la période 1, effet mesuré sur la période 2
rank = imp[["g0_p1", "g1_p1", "g2_p1"]].mean(axis=1).sort_values(ascending=False).index


def score_without(cols):
    X = X_valid.loc[~early].copy()
    for c in cols:
        X[c] = X[c].where(np.zeros(len(X), bool))  # remplacée par « manquant »
    return np.mean([average_precision_score(y_valid[~early], m.predict_proba(X)[:, 1]) for m in models.values()])


print("\nSuppression de variables (AUPRC, période 2, moyenne des 3 graines)")
print(f"  aucune : {score_without([]):.4f}")
for k in [10, 20, 50]:
    top = score_without(rank[:k])
    rand = [score_without(rng.choice(features, k, replace=False)) for _ in range(3)]
    print(f"  {k} variables : les plus importantes {top:.4f} | au hasard {np.mean(rand):.4f}", flush=True)