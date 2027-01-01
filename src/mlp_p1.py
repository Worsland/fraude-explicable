"""P1 : MLP avec embeddings, 3 configurations puis 3 graines (GPU ; le test n'est jamais évalué ici)."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
root = next(Path("/kaggle/input").rglob("train_transaction.csv")).parent
df = pd.read_csv(root / "train_transaction.csv")
df = df.merge(pd.read_csv(root / "train_identity.csv"), on="TransactionID", how="left")
df = df.sort_values(["TransactionDT", "TransactionID"]).reset_index(drop=True)
a, b = int(len(df) * 0.70), int(len(df) * 0.85)
df = df.iloc[:b]  # le test est écarté

feats = [c for c in df.columns if c not in ("TransactionID", "TransactionDT", "isFraud")]
num = [c for c in feats if pd.api.types.is_numeric_dtype(df[c])]
cat = [c for c in feats if c not in num]

# Numériques : log signé, standardisation apprise sur le train, manquants à 0 + indicateurs
x = df[num].to_numpy("float32")
x = np.sign(x) * np.log1p(np.abs(x))
mean, std = np.nan_to_num(np.nanmean(x[:a], 0)), np.nan_to_num(np.nanstd(x[:a], 0))
std[std == 0] = 1
miss = np.isnan(x)
keep = miss[:a].any(0)
x = np.clip(np.nan_to_num((x - mean) / std), -10, 10)
x = np.hstack([x, miss[:, keep].astype("float32")]).astype("float32")

# Catégorielles : 0 = manquant, rare ou inconnu ; vocabulaire appris sur le train
codes, sizes = [], []
for c in cat:
    counts = df[c].iloc[:a].value_counts()
    vocab = {v: i + 1 for i, v in enumerate(counts[counts >= 100].index)}
    codes.append(df[c].map(vocab).fillna(0).to_numpy("int64"))
    sizes.append(len(vocab) + 1)
codes = np.stack(codes, 1)
y = df.isFraud.to_numpy("float32")
y_valid = y[a:]

X, C, Y = torch.from_numpy(x).to(DEVICE), torch.from_numpy(codes).to(DEVICE), torch.from_numpy(y).to(DEVICE)


class MLP(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        dims = [min(32, (s + 1) // 2 + 1) for s in sizes]
        self.emb = nn.ModuleList([nn.Embedding(s, d) for s, d in zip(sizes, dims)])
        layers, n = [], x.shape[1] + sum(dims)
        for _ in range(3):
            layers += [nn.Linear(n, width), nn.BatchNorm1d(width), nn.ReLU(), nn.Dropout(dropout)]
            n = width
        self.net = nn.Sequential(*layers, nn.Linear(n, 1))

    def forward(self, xn, xc):
        e = [emb(xc[:, i]) for i, emb in enumerate(self.emb)]
        return self.net(torch.cat([xn, *e], 1)).squeeze(1)


def train(width, dropout, seed, epochs=40, patience=6, bs=2048):
    torch.manual_seed(seed)
    model = MLP(width, dropout).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()
    best, best_p, best_ep = -1, None, 0
    for ep in range(1, epochs + 1):
        model.train()
        for i in torch.randperm(a, device=DEVICE).split(bs):
            if len(i) < 2:
                continue
            opt.zero_grad()
            loss_fn(model(X[i], C[i]), Y[i]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            p = torch.cat([torch.sigmoid(model(X[i], C[i]))
                           for i in torch.arange(a, b, device=DEVICE).split(8192)]).cpu().numpy()
        ap = average_precision_score(y_valid, p)
        if ap > best:
            best, best_p, best_ep = ap, p, ep
        elif ep - best_ep >= patience:
            break
    return best_p, best, best_ep


def recall_at(y, p, rate):
    top = np.argsort(-p)[: int(len(p) * rate)]
    return y[top].sum() / y.sum()


configs = [(256, 0.2), (512, 0.3), (1024, 0.4)]
scores = {}
for cfg in configs:
    _, scores[cfg], ep = train(*cfg, seed=0)
    print(f"largeur={cfg[0]}, dropout={cfg[1]}: AUPRC={scores[cfg]:.4f}, époque={ep}", flush=True)

best_cfg = max(scores, key=scores.get)
preds = [train(*best_cfg, seed=s)[0] for s in [0, 1, 2]]
rows = np.array([[average_precision_score(y_valid, p), roc_auc_score(y_valid, p),
                  brier_score_loss(y_valid, p), recall_at(y_valid, p, .01), recall_at(y_valid, p, .05)]
                 for p in preds])
print(f"\nMeilleure configuration={best_cfg}, 3 graines (moyenne ± écart-type)")
for name, m, s in zip(["AUPRC", "AUC-ROC", "Brier", "Rappel 1%", "Rappel 5%"], rows.mean(0), rows.std(0, ddof=1)):
    print(f"{name}: {m:.4f} ± {s:.4f}")
rng = np.random.default_rng(0)
boot = []
for _ in range(200):
    i = rng.integers(0, len(y_valid), len(y_valid))
    boot.append(np.mean([average_precision_score(y_valid[i], p[i]) for p in preds]))
print(f"IC95 AUPRC=[{np.quantile(boot, .025):.4f}, {np.quantile(boot, .975):.4f}]")
np.save("valid_pred_mlp.npy", np.array(preds))