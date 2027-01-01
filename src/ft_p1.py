"""P1 : FT-Transformer (GPU ; le test n'est jamais évalué ici). CHRONO=True : mesure seulement la durée."""
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

CHRONO = True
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

# Numériques : log signé, standardisation apprise sur le train ; un token par variable
x = df[num].to_numpy("float32")
x = np.sign(x) * np.log1p(np.abs(x))
mean, std = np.nan_to_num(np.nanmean(x[:a], 0)), np.nan_to_num(np.nanstd(x[:a], 0))
std[std == 0] = 1
miss = np.isnan(x)
x = np.clip(np.nan_to_num((x - mean) / std), -10, 10).astype("float32")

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

X, C, Y = (torch.from_numpy(v).to(DEVICE) for v in (x, codes, y))
M = torch.from_numpy(miss).to(DEVICE)


class FTTransformer(nn.Module):
    def __init__(self, d, n_layers):
        super().__init__()
        self.w = nn.Parameter(torch.randn(len(num), d) * 0.02)
        self.bias = nn.Parameter(torch.randn(len(num), d) * 0.02)
        self.missing = nn.Parameter(torch.randn(len(num), d) * 0.02)
        self.emb = nn.ModuleList([nn.Embedding(s, d) for s in sizes])
        self.cls = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, 8, d * 2, dropout=0.1, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.ReLU(), nn.Linear(d, 1))

    def forward(self, i):
        tn = X[i].unsqueeze(-1) * self.w + self.bias + M[i].unsqueeze(-1) * self.missing
        tc = torch.stack([emb(C[i, j]) for j, emb in enumerate(self.emb)], 1)
        t = torch.cat([self.cls.expand(len(i), -1, -1), tn, tc], 1)
        return self.head(self.encoder(t)[:, 0]).squeeze(1)


def train(d, n_layers, seed, epochs=20, patience=4, bs=256):
    torch.manual_seed(seed)
    model = FTTransformer(d, n_layers).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-5)
    scaler = torch.amp.GradScaler(DEVICE)
    loss_fn = nn.BCEWithLogitsLoss()
    best, best_p, best_ep = -1, None, 0
    for ep in range(1, epochs + 1):
        model.train()
        start = time.time()
        batches = torch.randperm(a, device=DEVICE).split(bs)
        for step, i in enumerate(batches, 1):
            opt.zero_grad()
            with torch.autocast(DEVICE):
                loss = loss_fn(model(i), Y[i])
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            if CHRONO and step == 100:
                minutes = (time.time() - start) / 100 * len(batches) / 60
                print(f"d={d}, couches={n_layers} : environ {minutes:.1f} min d'entraînement par époque", flush=True)
                return
        model.eval()
        with torch.no_grad(), torch.autocast(DEVICE):
            p = torch.cat([torch.sigmoid(model(i).float())
                           for i in torch.arange(a, b, device=DEVICE).split(512)]).cpu().numpy()
        ap = average_precision_score(y_valid, p)
        print(f"  graine {seed}, époque {ep}: AUPRC={ap:.4f}, {(time.time() - start) / 60:.1f} min", flush=True)
        if ap > best:
            best, best_p, best_ep = ap, p, ep
        elif ep - best_ep >= patience:
            break
    return best_p, best, best_ep


if CHRONO:
    for cfg in [(64, 2), (64, 3), (128, 2)]:
        train(*cfg, seed=0)
    raise SystemExit


def recall_at(y, p, rate):
    top = np.argsort(-p)[: int(len(p) * rate)]
    return y[top].sum() / y.sum()


configs = [(64, 2), (64, 3), (128, 2)]
scores = {}
for cfg in configs:
    _, scores[cfg], ep = train(*cfg, seed=0)
    print(f"d={cfg[0]}, couches={cfg[1]}: AUPRC={scores[cfg]:.4f}, époque={ep}", flush=True)

best_cfg = max(scores, key=scores.get)
preds = []
for s in [0, 1, 2]:
    preds.append(train(*best_cfg, seed=s)[0])
    np.save(f"valid_pred_ft_seed{s}.npy", preds[-1])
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
np.save("valid_pred_ft.npy", np.array(preds))