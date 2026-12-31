"""Référence P1 : régression logistique (le test n'est jamais évalué ici)."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def load():
    root = next(Path("/kaggle/input").rglob("train_transaction.csv")).parent
    df = pd.read_csv(root / "train_transaction.csv")
    df = df.merge(pd.read_csv(root / "train_identity.csv"), on="TransactionID", how="left")
    num = df.select_dtypes("number").columns
    df[num.drop(["TransactionID", "TransactionDT"])] = df[num.drop(["TransactionID", "TransactionDT"])].astype("float32")
    return df.sort_values(["TransactionDT", "TransactionID"]).reset_index(drop=True)


def recall_at(y, p, rate):
    top = np.argsort(-p)[: int(len(p) * rate)]
    return y[top].sum() / y.sum()


def main():
    df = load()
    a, b = int(len(df) * 0.70), int(len(df) * 0.85)
    train, valid = df.iloc[:a], df.iloc[a:b]
    features = [c for c in df.columns if c not in ("TransactionID", "TransactionDT", "isFraud")]
    num = [c for c in features if pd.api.types.is_numeric_dtype(df[c])]
    cat = [c for c in features if c not in num]

    prep = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler()), num),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=100,
                              sparse_output=False, dtype=np.float32), cat),
    ])
    X_train = prep.fit_transform(train[features])
    X_valid = prep.transform(valid[features])
    y_train, y_valid = train.isFraud.to_numpy(int), valid.isFraud.to_numpy(int)

    results = {}
    for C in [0.01, 0.1, 1.0]:
        model = LogisticRegression(C=C, max_iter=200).fit(X_train, y_train)
        p = model.predict_proba(X_valid)[:, 1]
        results[C] = (average_precision_score(y_valid, p), p)
        print(f"C={C}: AUPRC={results[C][0]:.4f}, itérations={model.n_iter_[0]}")

    best = max(results, key=lambda c: results[c][0])
    ap, p = results[best]
    rng = np.random.default_rng(0)
    boot = [average_precision_score(y_valid[i], p[i])
            for i in (rng.integers(0, len(p), len(p)) for _ in range(200))]
    print(f"\nMeilleur C={best}")
    print(f"AUPRC={ap:.4f}  IC95=[{np.quantile(boot, .025):.4f}, {np.quantile(boot, .975):.4f}]")
    print(f"AUC-ROC={roc_auc_score(y_valid, p):.4f}  Brier={brier_score_loss(y_valid, p):.4f}")
    for r in (0.01, 0.05):
        print(f"Rappel à {r:.0%} d'alertes={recall_at(y_valid, p, r):.4f}")
    np.save("valid_pred_logreg.npy", p)


if __name__ == "__main__":
    main()