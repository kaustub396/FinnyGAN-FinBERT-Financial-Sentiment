"""
Augmentation Baselines Comparison for Reviewer M2
===================================================
Compares 5 augmentation strategies on FiQA sentiment classification:
  1. FinBERT-only          (no augmentation)
  2. FinBERT + SMOTE       (CPU — oversampling in embedding space)
  3. FinBERT + Mixup       (CPU — convex interpolation in embedding space)
  4. FinBERT + VAE         (GPU if available — learned latent augmentation)
  5. FinnyGAN              (GPU — adversarial class-conditional augmentation)

Seeds: 42, 43, 44
Results -> E:/Research-8177/FinnyGAN_Review1/data/augmentation_baselines.csv
Figure  -> E:/Research-8177/FinnyGAN_Review1/figures/augmentation_baselines.png
"""

import os, time, warnings, random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")

from torch.utils.data import Dataset, DataLoader, TensorDataset
from transformers import (
    BertTokenizer, BertModel,
    BertForSequenceClassification,
    TrainingArguments, Trainer,
)
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
try:
    from imblearn.over_sampling import SMOTE as _SMOTE
    _HAS_IMBLEARN = True
except ImportError:
    _HAS_IMBLEARN = False
    print("[INFO] imbalanced-learn not found — using built-in SMOTE fallback.")

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────────────────────
FIQA_TRAIN   = r"E:\Research-8177\fiqa_train.csv"
FIQA_TEST    = r"E:\Research-8177\fiqa_test.csv"
OUT_CSV      = r"E:\Research-8177\FinnyGAN_Review1\data\augmentation_baselines.csv"
OUT_FIG      = r"E:\Research-8177\FinnyGAN_Review1\figures\augmentation_baselines.png"
os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
os.makedirs(os.path.dirname(OUT_FIG), exist_ok=True)

# ─────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────
FINBERT_MODEL  = "yiyanghkust/finbert-tone"
SEEDS          = [42, 43, 44]
NUM_LABELS     = 3
MAX_LEN        = 128
BATCH_SIZE     = 16
EPOCHS         = 3
LR             = 2e-5
GAN_EPOCHS     = 50
NOISE_DIM      = 100
EMBED_DIM      = 768
N_SYNTHETIC    = 1000    # synthetic samples per method
VAE_LATENT_DIM = 128
VAE_EPOCHS     = 30

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")

LABEL_MAP     = {"neutral": 0, "positive": 1, "negative": 2}
LABEL_MAP_INT = {0: "neutral", 1: "positive", 2: "negative"}

# ─────────────────────────────────────────────────────────────
# DATASET
# ─────────────────────────────────────────────────────────────
def load_fiqa(path):
    df = pd.read_csv(path)
    text_col  = "sentence" if "sentence" in df.columns else df.columns[0]
    label_col = "label"    if "label"    in df.columns else df.columns[1]
    texts  = df[text_col].tolist()
    labels = [
        LABEL_MAP.get(str(l).strip().lower(), int(l))
        if str(l).strip().lower() in LABEL_MAP else int(l)
        for l in df[label_col].tolist()
    ]
    return texts, labels


class FiQADataset(Dataset):
    def __init__(self, texts, labels, tokenizer):
        self.enc    = tokenizer(texts, truncation=True, max_length=MAX_LEN,
                                padding="max_length", return_tensors=None)
        self.labels = labels

    def __len__(self): return len(self.labels)

    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.enc.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item


class EmbeddingDataset(Dataset):
    """Dataset of pre-extracted embeddings + labels (for augmented training)."""
    def __init__(self, embeddings, labels, tokenizer, orig_texts):
        # Store original tokenized data too (for the classifier)
        self.embeddings = torch.tensor(embeddings, dtype=torch.float32)
        self.labels     = torch.tensor(labels, dtype=torch.long)

    def __len__(self): return len(self.labels)

    def __getitem__(self, idx):
        return {"embedding": self.embeddings[idx], "labels": self.labels[idx]}


# ─────────────────────────────────────────────────────────────
# EMBEDDING EXTRACTOR
# ─────────────────────────────────────────────────────────────
def extract_embeddings(texts, tokenizer, model, batch_size=32):
    model.eval()
    all_embs = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        enc   = tokenizer(batch, truncation=True, max_length=MAX_LEN,
                          padding="max_length", return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            out = model(**enc, output_hidden_states=True)
            emb = out.hidden_states[-1][:, 0, :]  # [CLS] token
        all_embs.append(emb.cpu().numpy())
    return np.vstack(all_embs)


# ─────────────────────────────────────────────────────────────
# AUGMENTATION METHODS
# ─────────────────────────────────────────────────────────────

# 1. SMOTE
def smote_augment(train_embs, train_labels, n_synthetic):
    """SMOTE oversampling in the embedding space. CPU-bound."""
    if _HAS_IMBLEARN:
        unique, counts = np.unique(train_labels, return_counts=True)
        max_count = max(counts) + (n_synthetic // len(unique))
        strategy  = {cls: max_count for cls in unique}
        sm = _SMOTE(sampling_strategy=strategy, random_state=42, k_neighbors=5)
        aug_embs, aug_labels = sm.fit_resample(train_embs, train_labels)
        return aug_embs, aug_labels
    else:
        # Built-in fallback: k-NN interpolation per class
        rng = np.random.default_rng(42)
        aug_embs, aug_labels = list(train_embs), list(train_labels)
        n_per = n_synthetic // len(np.unique(train_labels))
        for cls in np.unique(train_labels):
            cls_embs = train_embs[train_labels == cls]
            k = min(5, len(cls_embs) - 1)
            for _ in range(n_per):
                idx = rng.integers(0, len(cls_embs))
                anchor = cls_embs[idx]
                # find k nearest neighbours (L2)
                dists  = np.linalg.norm(cls_embs - anchor, axis=1)
                dists[idx] = np.inf
                nn_idx = np.argsort(dists)[:k]
                chosen = cls_embs[rng.choice(nn_idx)]
                lam    = rng.random()
                aug_embs.append(lam * anchor + (1 - lam) * chosen)
                aug_labels.append(cls)
        return np.array(aug_embs), np.array(aug_labels)


# 2. Mixup
def mixup_augment(train_embs, train_labels, n_synthetic, alpha=0.4):
    """Mixup: convex interpolation between random pairs. CPU-bound."""
    n = len(train_embs)
    aug_embs   = []
    aug_labels = []
    rng = np.random.default_rng(42)
    for _ in range(n_synthetic):
        i, j   = rng.integers(0, n, size=2)
        lam    = rng.beta(alpha, alpha)
        emb    = lam * train_embs[i] + (1 - lam) * train_embs[j]
        # Hard label: majority class
        label  = train_labels[i] if lam >= 0.5 else train_labels[j]
        aug_embs.append(emb)
        aug_labels.append(label)
    combined_embs   = np.vstack([train_embs, np.array(aug_embs)])
    combined_labels = np.concatenate([train_labels, np.array(aug_labels)])
    return combined_embs, combined_labels


# 3. VAE
class VAE(nn.Module):
    def __init__(self, input_dim=768, latent_dim=128):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 512), nn.ReLU(),
            nn.Linear(512, 256),       nn.ReLU(),
        )
        self.mu_layer  = nn.Linear(256, latent_dim)
        self.log_var   = nn.Linear(256, latent_dim)
        self.decoder   = nn.Sequential(
            nn.Linear(latent_dim, 256), nn.ReLU(),
            nn.Linear(256, 512),        nn.ReLU(),
            nn.Linear(512, input_dim),
        )

    def reparameterize(self, mu, log_var):
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        h      = self.encoder(x)
        mu     = self.mu_layer(h)
        lv     = self.log_var(h)
        z      = self.reparameterize(mu, lv)
        recon  = self.decoder(z)
        return recon, mu, lv


def vae_loss(recon, x, mu, log_var):
    recon_loss = nn.functional.mse_loss(recon, x, reduction="sum")
    kld        = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp())
    return recon_loss + kld


def vae_augment(train_embs, train_labels, n_synthetic, seed=42):
    """VAE-based augmentation per class. GPU if available."""
    torch.manual_seed(seed)
    aug_embs, aug_labels = [], []

    for cls in np.unique(train_labels):
        cls_embs = train_embs[train_labels == cls]
        tensor   = torch.tensor(cls_embs, dtype=torch.float32).to(DEVICE)

        vae = VAE(input_dim=EMBED_DIM, latent_dim=VAE_LATENT_DIM).to(DEVICE)
        opt = torch.optim.Adam(vae.parameters(), lr=1e-3)

        loader = DataLoader(TensorDataset(tensor), batch_size=32, shuffle=True)
        vae.train()
        for _ in range(VAE_EPOCHS):
            for (batch,) in loader:
                opt.zero_grad()
                recon, mu, lv = vae(batch)
                loss = vae_loss(recon, batch, mu, lv)
                loss.backward()
                opt.step()

        # Generate synthetic
        vae.eval()
        n_per_cls = n_synthetic // len(np.unique(train_labels))
        with torch.no_grad():
            z        = torch.randn(n_per_cls, VAE_LATENT_DIM).to(DEVICE)
            synth    = vae.decoder(z).cpu().numpy()
        aug_embs.append(synth)
        aug_labels.extend([cls] * n_per_cls)

    combined_embs   = np.vstack([train_embs] + aug_embs)
    combined_labels = np.concatenate([train_labels, np.array(aug_labels)])
    return combined_embs, combined_labels


# 4. GAN (FinnyGAN)
class Generator(nn.Module):
    def __init__(self, noise_dim=100, embed_dim=768):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(noise_dim, 512), nn.LeakyReLU(0.2),
            nn.Linear(512, 1024),      nn.LeakyReLU(0.2),
            nn.Linear(1024, embed_dim),
        )
    def forward(self, z): return self.net(z)


class Discriminator(nn.Module):
    def __init__(self, embed_dim=768):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim, 512), nn.LeakyReLU(0.2),
            nn.Linear(512, 256),       nn.LeakyReLU(0.2),
            nn.Linear(256, 1),         nn.Sigmoid(),
        )
    def forward(self, x): return self.net(x)


def gan_augment(train_embs, train_labels, n_synthetic, seed=42):
    """Class-conditional GAN augmentation. GPU-accelerated."""
    torch.manual_seed(seed)
    aug_embs, aug_labels = [], []
    bce = nn.BCELoss()

    for cls in np.unique(train_labels):
        cls_embs = train_embs[train_labels == cls]
        tensor   = torch.tensor(cls_embs, dtype=torch.float32).to(DEVICE)

        G = Generator(NOISE_DIM, EMBED_DIM).to(DEVICE)
        D = Discriminator(EMBED_DIM).to(DEVICE)
        opt_G = torch.optim.Adam(G.parameters(), lr=2e-4, betas=(0.5, 0.999))
        opt_D = torch.optim.Adam(D.parameters(), lr=2e-4, betas=(0.5, 0.999))

        loader = DataLoader(TensorDataset(tensor), batch_size=32,
                            shuffle=True, drop_last=True)

        for _ in range(GAN_EPOCHS):
            for (real_batch,) in loader:
                bs   = real_batch.size(0)
                real = real_batch.to(DEVICE)
                # Train D
                opt_D.zero_grad()
                z    = torch.randn(bs, NOISE_DIM).to(DEVICE)
                fake = G(z).detach()
                d_real = D(real)
                d_fake = D(fake)
                loss_D = bce(d_real, torch.ones(bs, 1).to(DEVICE)) + \
                         bce(d_fake, torch.zeros(bs, 1).to(DEVICE))
                loss_D.backward(); opt_D.step()
                # Train G
                opt_G.zero_grad()
                z    = torch.randn(bs, NOISE_DIM).to(DEVICE)
                fake = G(z)
                loss_G = bce(D(fake), torch.ones(bs, 1).to(DEVICE))
                loss_G.backward(); opt_G.step()

        # Generate synthetic
        G.eval()
        n_per_cls = n_synthetic // len(np.unique(train_labels))
        with torch.no_grad():
            z     = torch.randn(n_per_cls, NOISE_DIM).to(DEVICE)
            synth = G(z).cpu().numpy()
        aug_embs.append(synth)
        aug_labels.extend([cls] * n_per_cls)

    combined_embs   = np.vstack([train_embs] + aug_embs)
    combined_labels = np.concatenate([train_labels, np.array(aug_labels)])
    return combined_embs, combined_labels


# ─────────────────────────────────────────────────────────────
# CLASSIFIER (embedding-based MLP head on top of frozen FinBERT)
# ─────────────────────────────────────────────────────────────
class EmbeddingClassifier(nn.Module):
    def __init__(self, embed_dim=768, num_labels=3, dropout=0.1):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(embed_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_labels),
        )

    def forward(self, x): return self.classifier(x)


def train_and_eval_embeddings(train_embs, train_labels,
                              test_embs, test_labels, seed=42):
    """Train an MLP classifier on (possibly augmented) embeddings, eval on test."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    X_train = torch.tensor(train_embs, dtype=torch.float32)
    y_train = torch.tensor(train_labels, dtype=torch.long)
    X_test  = torch.tensor(test_embs,  dtype=torch.float32)
    y_test  = torch.tensor(test_labels, dtype=torch.long)

    train_ds = TensorDataset(X_train, y_train)
    loader   = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)

    model = EmbeddingClassifier(EMBED_DIM, NUM_LABELS).to(DEVICE)
    opt   = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    crit  = nn.CrossEntropyLoss()

    model.train()
    for _ in range(EPOCHS):
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        logits = model(X_test.to(DEVICE)).cpu()
        preds  = logits.argmax(dim=1).numpy()

    labels = y_test.numpy()
    return {
        "accuracy":  accuracy_score(labels, preds),
        "f1":        f1_score(labels, preds, average="weighted"),
        "precision": precision_score(labels, preds, average="weighted", zero_division=0),
        "recall":    recall_score(labels, preds, average="weighted", zero_division=0),
    }


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Loading FiQA data...")
    train_texts, train_labels_raw = load_fiqa(FIQA_TRAIN)
    test_texts,  test_labels_raw  = load_fiqa(FIQA_TEST)
    train_labels = np.array(train_labels_raw)
    test_labels  = np.array(test_labels_raw)

    print("Loading FinBERT tokenizer and encoder...")
    tokenizer = BertTokenizer.from_pretrained(FINBERT_MODEL)
    encoder   = BertModel.from_pretrained(FINBERT_MODEL).to(DEVICE)
    encoder.eval()

    print("Extracting FinBERT embeddings for train set...")
    t0 = time.time()
    train_embs = extract_embeddings(train_texts, tokenizer, encoder)
    print(f"  Train embeddings: {train_embs.shape} [{time.time()-t0:.1f}s]")

    print("Extracting FinBERT embeddings for test set...")
    t0 = time.time()
    test_embs = extract_embeddings(test_texts, tokenizer, encoder)
    print(f"  Test embeddings:  {test_embs.shape} [{time.time()-t0:.1f}s]")

    # Free encoder GPU memory
    encoder.cpu()
    torch.cuda.empty_cache()

    # ── Run all methods ──────────────────────────────────────
    methods = {
        "FinBERT-only":   lambda te, tl: (te, tl),
        "SMOTE":          lambda te, tl: smote_augment(te, tl, N_SYNTHETIC),
        "Mixup":          lambda te, tl: mixup_augment(te, tl, N_SYNTHETIC),
        "VAE":            lambda te, tl: vae_augment(te, tl, N_SYNTHETIC),
        "FinnyGAN (ours)": lambda te, tl: gan_augment(te, tl, N_SYNTHETIC),
    }

    records = []
    for method_name, aug_fn in methods.items():
        print(f"\n{'='*55}")
        print(f"Method: {method_name}")
        for seed in SEEDS:
            print(f"  Seed {seed}...", end=" ", flush=True)
            random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

            t_aug_start = time.time()
            aug_embs, aug_labels = aug_fn(train_embs.copy(), train_labels.copy())
            aug_time = time.time() - t_aug_start

            t_train_start = time.time()
            metrics = train_and_eval_embeddings(
                aug_embs, aug_labels, test_embs, test_labels, seed=seed
            )
            train_time = time.time() - t_train_start

            print(f"Acc={metrics['accuracy']:.4f}  F1={metrics['f1']:.4f}  "
                  f"[aug={aug_time:.1f}s, train={train_time:.1f}s]")

            records.append({
                "method":       method_name,
                "seed":         seed,
                "aug_time_s":   round(aug_time, 2),
                "train_time_s": round(train_time, 2),
                **{k: round(v, 4) for k, v in metrics.items()},
            })

    # ── Save CSV ─────────────────────────────────────────────
    df = pd.DataFrame(records)
    df.to_csv(OUT_CSV, index=False)
    print(f"\nResults saved -> {OUT_CSV}")

    # ── Summary table ─────────────────────────────────────────
    summary = df.groupby("method").agg(
        mean_acc  =("accuracy", "mean"),
        std_acc   =("accuracy", "std"),
        mean_f1   =("f1",       "mean"),
        std_f1    =("f1",       "std"),
        mean_aug_s=("aug_time_s","mean"),
    ).reset_index()

    # Sort by mean_acc descending
    summary = summary.sort_values("mean_acc", ascending=False)
    print("\n--- Summary ------------------------------------------")
    print(summary.to_string(index=False))

    # ── Plot ─────────────────────────────────────────────────
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Augmentation Baselines on FiQA Sentiment (FinBERT encoder, MLP head)",
                 fontsize=12, fontweight="bold")

    colors = {
        "FinBERT-only":    "#6c757d",
        "SMOTE":           "#0077b6",
        "Mixup":           "#00b4d8",
        "VAE":             "#90e0ef",
        "FinnyGAN (ours)": "#d62828",
    }
    methods_ordered = summary["method"].tolist()
    x = np.arange(len(methods_ordered))
    bar_colors = [colors.get(m, "#aaa") for m in methods_ordered]

    # Accuracy
    bars1 = ax1.bar(x, summary["mean_acc"], color=bar_colors,
                    yerr=summary["std_acc"], capsize=4, edgecolor="white", linewidth=0.8)
    ax1.set_xticks(x); ax1.set_xticklabels(methods_ordered, rotation=20, ha="right")
    ax1.set_ylabel("Accuracy"); ax1.set_title("Mean Accuracy (3 seeds)")
    ax1.set_ylim(min(summary["mean_acc"]) - 0.05, min(max(summary["mean_acc"]) + 0.05, 1.0))
    for bar, val in zip(bars1, summary["mean_acc"]):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003,
                 f"{val:.4f}", ha="center", va="bottom", fontsize=8)

    # F1
    bars2 = ax2.bar(x, summary["mean_f1"], color=bar_colors,
                    yerr=summary["std_f1"], capsize=4, edgecolor="white", linewidth=0.8)
    ax2.set_xticks(x); ax2.set_xticklabels(methods_ordered, rotation=20, ha="right")
    ax2.set_ylabel("Weighted F1"); ax2.set_title("Mean F1-Score (3 seeds)")
    ax2.set_ylim(min(summary["mean_f1"]) - 0.05, min(max(summary["mean_f1"]) + 0.05, 1.0))
    for bar, val in zip(bars2, summary["mean_f1"]):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003,
                 f"{val:.4f}", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    plt.savefig(OUT_FIG, dpi=150, bbox_inches="tight")
    print(f"Figure saved -> {OUT_FIG}")

    # ── LaTeX snippet ─────────────────────────────────────────
    print("\n--- LaTeX table snippet (paste into paper) ------------")
    print(r"\begin{table}[!htbp]")
    print(r"\centering")
    print(r"\caption{Comparison of embedding-space augmentation strategies on FiQA (mean $\pm$ std over 3 seeds).}")
    print(r"\label{tab:aug_baselines}")
    print(r"\small")
    print(r"\begin{tabular}{lcccc}")
    print(r"\hline")
    print(r"\textbf{Method} & \textbf{Acc} & \textbf{Std} & \textbf{F1} & \textbf{Std} \\")
    print(r"\hline")
    for _, row in summary.iterrows():
        prefix = r"\textbf{" if "FinnyGAN" in row["method"] else ""
        suffix = r"}" if "FinnyGAN" in row["method"] else ""
        print(f"{prefix}{row['method']}{suffix} & "
              f"{row['mean_acc']:.4f} & {row['std_acc']:.4f} & "
              f"{row['mean_f1']:.4f} & {row['std_f1']:.4f} \\\\")
    print(r"\hline")
    print(r"\end{tabular}")
    print(r"\end{table}")
