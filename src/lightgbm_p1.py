"""P1 : LightGBM, 3 configurations puis 3 graines (le test n'est jamais évalué ici)."""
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
    return model.predict_proba(X_valid)[:, 1], model.best_iteration_


scores = {}
for leaves in [31, 63, 127]:
    p, it = train(leaves, seed=0)
    scores[leaves] = average_precision_score(y_valid, p)
    print(f"num_leaves={leaves}: AUPRC={scores[leaves]:.4f}, arbres={it}")

best = max(scores, key=scores.get)
preds, rows = [], []
for seed in [0, 1, 2]:
    p, _ = train(best, seed)
    preds.append(p)
    rows.append([average_precision_score(y_valid, p), roc_auc_score(y_valid, p),
                 brier_score_loss(y_valid, p), recall_at(y_valid, p, .01), recall_at(y_valid, p, .05)])
rows = np.array(rows)
print(f"\nMeilleur num_leaves={best}, 3 graines (moyenne ± écart-type)")
for name, m, s in zip(["AUPRC", "AUC-ROC", "Brier", "Rappel 1%", "Rappel 5%"], rows.mean(0), rows.std(0, ddof=1)):
    print(f"{name}: {m:.4f} ± {s:.4f}")

# IC95 : bootstrap des transactions, AUPRC moyenne des 3 graines
rng = np.random.default_rng(0)
boot = []
for _ in range(200):
    i = rng.integers(0, len(y_valid), len(y_valid))
    boot.append(np.mean([average_precision_score(y_valid[i], p[i]) for p in preds]))
print(f"IC95 AUPRC=[{np.quantile(boot, .025):.4f}, {np.quantile(boot, .975):.4f}]")
np.save("valid_pred_lgbm.npy", np.array(preds))