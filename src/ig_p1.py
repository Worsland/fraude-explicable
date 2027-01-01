"""P1 : Integrated Gradients et stabilité pour le MLP (GPU ; le test n'est jamais évalué ici)."""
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
    best, state, best_ep = -1, None, 0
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
            best, best_ep = ap, ep
            state = {k: v.clone() for k, v in model.state_dict().items()}
        elif ep - best_ep >= patience:
            break
    model.load_state_dict(state)
    return model.eval(), best


# À quelle variable d'origine appartient chaque colonne d'entrée du réseau
feat_id = {f: i for i, f in enumerate(feats)}
kept = [num[j] for j in np.flatnonzero(keep)]
dims = [min(32, (n + 1) // 2 + 1) for n in sizes]
owner = [feat_id[c] for c in num] + [feat_id[c] for c in kept]
for c, d in zip(cat, dims):
    owner += [feat_id[c]] * d
owner = torch.tensor(owner, device=DEVICE)


def integrated_gradients(model, idx, steps=50):
    """Référence : numériques à la moyenne du train, catégories à « inconnu »."""
    total = torch.zeros(len(feats), device=DEVICE)
    gap = []
    for i in torch.as_tensor(idx, device=DEVICE).split(256):
        with torch.no_grad():
            z = torch.cat([X[i]] + [emb(C[i, j]) for j, emb in enumerate(model.emb)], 1)
            z0 = torch.cat([torch.zeros_like(X[i])] + [emb(torch.zeros_like(C[i, j])) for j, emb in enumerate(model.emb)], 1)
        grads = torch.zeros_like(z)
        for k in range(steps):
            point = (z0 + (k + 0.5) / steps * (z - z0)).requires_grad_()
            grads += torch.autograd.grad(model.net(point).sum(), point)[0]
        attr = (z - z0) * grads / steps
        with torch.no_grad():
            diff = (model.net(z) - model.net(z0)).squeeze(1)
        gap.append(((attr.sum(1) - diff).abs() / (diff.abs() + 1)).mean().item())
        per_var = torch.zeros(len(i), len(feats), device=DEVICE).index_add_(1, owner, attr)
        total += per_var.abs().sum(0)
    return (total / len(idx)).cpu().numpy(), np.mean(gap)


dt = df.TransactionDT.to_numpy()[a:b]
early = (dt - dt[0]) / 86400 < 14
rng = np.random.default_rng(0)
samples = {name: a + rng.choice(np.flatnonzero(mask), min(2000, mask.sum()), replace=False)
           for name, mask in [("p1", early), ("p2", ~early)]}

imp, models = {}, {}
for seed in [0, 1, 2]:
    models[seed], ap = train(256, 0.2, seed)
    torch.save(models[seed].state_dict(), f"mlp_seed{seed}.pt")
    print(f"graine {seed}: AUPRC={ap:.4f}", flush=True)
    for name, idx in samples.items():
        imp[f"g{seed}_{name}"], gap = integrated_gradients(models[seed], idx)
        print(f"  IG {name} terminé, écart de complétude={gap:.4f}", flush=True)

imp = pd.DataFrame(imp, index=feats)
imp.to_csv("ig_importance.csv")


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

print("\nTop 20 des variables (moyenne |IG|)")
print(imp.mean(axis=1).nlargest(20).round(4).to_string())

# Test de suppression : classement appris sur la période 1, effet mesuré sur la période 2
rank = imp[["g0_p1", "g1_p1", "g2_p1"]].mean(axis=1).sort_values(ascending=False).index
late = torch.as_tensor(a + np.flatnonzero(~early), device=DEVICE)
y_late = y_valid[~early]


def score_without(cols):
    xn, xc = X[late].clone(), C[late].clone()
    for c in cols:
        if c in num:
            xn[:, num.index(c)] = 0
            if c in kept:
                xn[:, len(num) + kept.index(c)] = 1
        else:
            xc[:, cat.index(c)] = 0
    scores = []
    with torch.no_grad():
        for m in models.values():
            p = torch.cat([m(u, v) for u, v in zip(xn.split(8192), xc.split(8192))])
            scores.append(average_precision_score(y_late, p.cpu().numpy()))
    return np.mean(scores)


print("\nSuppression de variables (AUPRC, période 2, moyenne des 3 graines)")
print(f"  aucune : {score_without([]):.4f}")
for k in [10, 20, 50]:
    top = score_without(list(rank[:k]))
    rand = [score_without(list(rng.choice(feats, k, replace=False))) for _ in range(3)]
    print(f"  {k} variables : les plus importantes {top:.4f} | au hasard {np.mean(rand):.4f}", flush=True)