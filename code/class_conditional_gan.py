"""
Class-Conditional GAN: Fixed FinnyGAN
======================================
Addresses the critical bug in the original FinnyGAN where synthetic
embeddings received RANDOM labels. This version:

  1. For each class c in {0, 1, 2}: extract real embeddings of class c,
     train a separate GAN on those embeddings.
  2. Generate synthetic embeddings WITH the correct label c.
  3. Combine all class-conditional synthetic embeddings.
  4. Fine-tune FinBERT on real + class-conditional synthetic data.
  5. Compare with original FinnyGAN (random-label assignment).

Outputs:
  - data/conditional_gan_results.csv
"""

import os, sys, random, warnings
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from transformers import BertTokenizer, BertForSequenceClassification, BertModel
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

# ──────────────────────────── paths ────────────────────────────
TRAIN_CSV  = r"E:\Research-8177\fiqa_train.csv"
TEST_CSV   = r"E:\Research-8177\fiqa_test.csv"
BASE_MODEL = "yiyanghkust/finbert-tone"
OUT_DATA   = r"E:\Research-8177\FinnyGAN_Review1\data"
OUT_FIG    = r"E:\Research-8177\FinnyGAN_Review1\figures"
os.makedirs(OUT_DATA, exist_ok=True)
os.makedirs(OUT_FIG, exist_ok=True)

# ──────────────────────────── hyper-params ─────────────────────
SEEDS       = [42, 43, 44]
EPOCHS      = 3
LR          = 2e-5
BATCH_SIZE  = 16
GAN_EPOCHS  = 50
NOISE_DIM   = 100
EMBED_DIM   = 768
NUM_LABELS  = 3
N_SYNTH     = 1000          # total synthetic samples
LABEL_MAP   = {0: "Neutral", 1: "Positive", 2: "Negative"}
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ──────────────────────────── GAN ──────────────────────────────
class Generator(nn.Module):
    def __init__(self, noise_dim=100, embed_dim=768):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(noise_dim, 512),  nn.LeakyReLU(0.2),
            nn.Linear(512, 1024),       nn.LeakyReLU(0.2),
            nn.Linear(1024, embed_dim),
        )

    def forward(self, z):
        return self.net(z)


class Discriminator(nn.Module):
    def __init__(self, embed_dim=768):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim, 512), nn.LeakyReLU(0.2),
            nn.Linear(512, 256),       nn.LeakyReLU(0.2),
            nn.Linear(256, 1),         nn.Sigmoid(),
        )

    def forward(self, x):
        return self.net(x)


# ──────────────────────────── helpers ──────────────────────────
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def tokenize(texts, tokenizer, max_len=128):
    enc = tokenizer(
        list(texts), padding="max_length", truncation=True,
        max_length=max_len, return_tensors="pt",
    )
    return enc["input_ids"], enc["attention_mask"]


def extract_embeddings(texts, tokenizer, device=DEVICE, batch_size=32):
    """Extract [CLS] embeddings from the base FinBERT encoder."""
    encoder = BertModel.from_pretrained(BASE_MODEL).to(device).eval()
    ids, masks = tokenize(texts, tokenizer)
    dataset = TensorDataset(ids, masks)
    loader  = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    all_emb = []
    with torch.no_grad():
        for batch_ids, batch_masks in loader:
            out = encoder(batch_ids.to(device), attention_mask=batch_masks.to(device))
            cls = out.last_hidden_state[:, 0, :]
            all_emb.append(cls.cpu())
    del encoder
    torch.cuda.empty_cache()
    return torch.cat(all_emb, dim=0)


def train_gan_on_embeddings(embeddings, seed, gan_epochs=GAN_EPOCHS,
                             noise_dim=NOISE_DIM):
    """Train a GAN on a set of embeddings. Returns trained Generator."""
    set_seed(seed)
    G = Generator(noise_dim, EMBED_DIM).to(DEVICE)
    D = Discriminator(EMBED_DIM).to(DEVICE)
    opt_g = torch.optim.Adam(G.parameters(), lr=2e-4, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(D.parameters(), lr=2e-4, betas=(0.5, 0.999))
    criterion = nn.BCELoss()

    # Need at least 2 samples for a batch; skip tiny classes
    if len(embeddings) < 2:
        print(f"    [WARN] Only {len(embeddings)} samples -- skipping GAN training")
        G.eval()
        return G

    bs = min(64, len(embeddings))
    loader = DataLoader(
        TensorDataset(embeddings),
        batch_size=bs, shuffle=True, drop_last=True,
    )
    G.train(); D.train()
    for epoch in range(gan_epochs):
        for (real_batch,) in loader:
            real_batch = real_batch.to(DEVICE)
            cur_bs = real_batch.size(0)
            real_lbl = torch.ones(cur_bs, 1, device=DEVICE)
            fake_lbl = torch.zeros(cur_bs, 1, device=DEVICE)

            # Discriminator
            z = torch.randn(cur_bs, noise_dim, device=DEVICE)
            fake = G(z).detach()
            loss_d = criterion(D(real_batch), real_lbl) + criterion(D(fake), fake_lbl)
            opt_d.zero_grad(); loss_d.backward(); opt_d.step()

            # Generator
            z = torch.randn(cur_bs, noise_dim, device=DEVICE)
            fake = G(z)
            loss_g = criterion(D(fake), real_lbl)
            opt_g.zero_grad(); loss_g.backward(); opt_g.step()

    G.eval()
    return G


def generate_synthetic(G, n_samples, noise_dim=NOISE_DIM):
    with torch.no_grad():
        z = torch.randn(n_samples, noise_dim, device=DEVICE)
        return G(z).cpu()


def finetune_and_evaluate(
    train_ids, train_masks, train_labels,
    test_ids, test_masks, test_labels,
    seed, extra_embeddings=None, extra_labels=None,
):
    set_seed(seed)
    model = BertForSequenceClassification.from_pretrained(
        BASE_MODEL, num_labels=NUM_LABELS
    ).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

    real_ds = TensorDataset(train_ids, train_masks, train_labels)
    real_loader = DataLoader(real_ds, batch_size=BATCH_SIZE, shuffle=True)

    synth_loader = None
    if extra_embeddings is not None and extra_labels is not None:
        synth_ds = TensorDataset(extra_embeddings, extra_labels)
        synth_loader = DataLoader(synth_ds, batch_size=BATCH_SIZE, shuffle=True)

    loss_fn = nn.CrossEntropyLoss()
    model.train()
    for epoch in range(EPOCHS):
        for batch in real_loader:
            b_ids, b_masks, b_labels = [x.to(DEVICE) for x in batch]
            outputs = model(b_ids, attention_mask=b_masks, labels=b_labels)
            optimizer.zero_grad()
            outputs.loss.backward()
            optimizer.step()

        if synth_loader is not None:
            for s_emb, s_lbl in synth_loader:
                s_emb, s_lbl = s_emb.to(DEVICE), s_lbl.to(DEVICE)
                logits = model.classifier(model.dropout(s_emb))
                loss = loss_fn(logits, s_lbl)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

    model.eval()
    test_ds = TensorDataset(test_ids, test_masks, test_labels)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE)
    all_preds, all_true = [], []
    with torch.no_grad():
        for b_ids, b_masks, b_labels in test_loader:
            logits = model(b_ids.to(DEVICE), attention_mask=b_masks.to(DEVICE)).logits
            preds = logits.argmax(dim=-1).cpu().tolist()
            all_preds.extend(preds)
            all_true.extend(b_labels.tolist())

    acc  = accuracy_score(all_true, all_preds)
    f1   = f1_score(all_true, all_preds, average="weighted")
    prec = precision_score(all_true, all_preds, average="weighted", zero_division=0)
    rec  = recall_score(all_true, all_preds, average="weighted", zero_division=0)

    del model
    torch.cuda.empty_cache()
    return {"accuracy": acc, "f1": f1, "precision": prec, "recall": rec}


# ──────────────────────────── main ─────────────────────────────
def main():
    print(f"Device: {DEVICE}")
    train_df = pd.read_csv(TRAIN_CSV)
    test_df  = pd.read_csv(TEST_CSV)
    tokenizer = BertTokenizer.from_pretrained(BASE_MODEL)

    tr_ids, tr_masks = tokenize(train_df["text"], tokenizer)
    tr_labels = torch.tensor(train_df["label"].values, dtype=torch.long)
    te_ids, te_masks = tokenize(test_df["text"], tokenizer)
    te_labels = torch.tensor(test_df["label"].values, dtype=torch.long)

    # Extract all embeddings once
    print("Extracting FinBERT embeddings ...")
    set_seed(42)
    all_embs = extract_embeddings(train_df["text"].values, tokenizer)
    all_lbls = train_df["label"].values

    # Compute per-class synthetic counts proportional to class frequency
    class_counts = np.bincount(all_lbls, minlength=NUM_LABELS)
    class_fracs  = class_counts / class_counts.sum()
    synth_per_class = {
        c: max(1, int(round(N_SYNTH * class_fracs[c])))
        for c in range(NUM_LABELS)
    }
    # Adjust to sum exactly to N_SYNTH
    diff = N_SYNTH - sum(synth_per_class.values())
    synth_per_class[np.argmax(class_counts)] += diff

    print(f"Class distribution: {dict(enumerate(class_counts))}")
    print(f"Synthetic per class: {synth_per_class}")

    results = []

    for seed in SEEDS:
        print(f"\n{'='*60}\nSeed {seed}\n{'='*60}")

        # ── 1. FinBERT-only baseline ──
        print("  -> FinBERT-only ...")
        m = finetune_and_evaluate(
            tr_ids, tr_masks, tr_labels,
            te_ids, te_masks, te_labels, seed=seed,
        )
        results.append({"config": "FinBERT-only", "seed": seed, **m})
        print(f"    Acc={m['accuracy']:.4f}  F1={m['f1']:.4f}")

        # ── 2. Original FinnyGAN (random labels) ──
        print("  -> Original FinnyGAN (random labels) ...")
        set_seed(seed)
        G_all = train_gan_on_embeddings(all_embs, seed=seed)
        synth_emb = generate_synthetic(G_all, N_SYNTH)
        synth_lbl = torch.randint(0, NUM_LABELS, (N_SYNTH,))
        del G_all

        m = finetune_and_evaluate(
            tr_ids, tr_masks, tr_labels,
            te_ids, te_masks, te_labels, seed=seed,
            extra_embeddings=synth_emb, extra_labels=synth_lbl,
        )
        results.append({"config": "FinnyGAN-RandomLabel", "seed": seed, **m})
        print(f"    Acc={m['accuracy']:.4f}  F1={m['f1']:.4f}")

        # ── 3. Class-Conditional GAN (FIXED) ──
        print("  -> Class-Conditional GAN ...")
        cond_embs = []
        cond_lbls = []
        for c in range(NUM_LABELS):
            mask = all_lbls == c
            class_embs = all_embs[mask]
            n_gen = synth_per_class[c]
            print(f"    Class {c} ({LABEL_MAP[c]}): "
                  f"{mask.sum()} real samples, generating {n_gen} synthetic")

            G_c = train_gan_on_embeddings(class_embs, seed=seed + c)
            synth_c = generate_synthetic(G_c, n_gen)
            cond_embs.append(synth_c)
            cond_lbls.append(torch.full((n_gen,), c, dtype=torch.long))
            del G_c

        cond_embs = torch.cat(cond_embs, dim=0)
        cond_lbls = torch.cat(cond_lbls, dim=0)

        m = finetune_and_evaluate(
            tr_ids, tr_masks, tr_labels,
            te_ids, te_masks, te_labels, seed=seed,
            extra_embeddings=cond_embs, extra_labels=cond_lbls,
        )
        results.append({"config": "FinnyGAN-ClassConditional", "seed": seed, **m})
        print(f"    Acc={m['accuracy']:.4f}  F1={m['f1']:.4f}")

        torch.cuda.empty_cache()

    # ── Save results ──
    df = pd.DataFrame(results)
    csv_path = os.path.join(OUT_DATA, "conditional_gan_results.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nResults saved -> {csv_path}")

    # ── Print summary ──
    print("\n" + "=" * 70)
    print("SUMMARY (mean +/- std across seeds)")
    print("=" * 70)
    for config in df["config"].unique():
        sub = df[df["config"] == config]
        print(f"\n{config}:")
        for metric in ["accuracy", "f1", "precision", "recall"]:
            mu = sub[metric].mean()
            sd = sub[metric].std()
            print(f"  {metric:>10s}: {mu:.4f} +/- {sd:.4f}")

    # ── Plot comparison ──
    plot_comparison(df)


def plot_comparison(df: pd.DataFrame):
    """Bar chart comparing all three configs."""
    fig, ax = plt.subplots(figsize=(10, 5))

    configs = ["FinBERT-only", "FinnyGAN-RandomLabel", "FinnyGAN-ClassConditional"]
    agg = df.groupby("config")[["accuracy", "f1"]].agg(["mean", "std"])

    x = np.arange(len(configs))
    w = 0.30
    colors = ["#4C72B0", "#55A868"]
    for i, metric in enumerate(["accuracy", "f1"]):
        means = [agg.loc[c, (metric, "mean")] if c in agg.index else 0 for c in configs]
        stds  = [agg.loc[c, (metric, "std")]  if c in agg.index else 0 for c in configs]
        bars = ax.bar(x + i * w, means, w, yerr=stds, capsize=4,
                       label=metric.capitalize(), color=colors[i],
                       edgecolor="black", linewidth=0.5)
        for bar, m_val in zip(bars, means):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                    f"{m_val:.3f}", ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x + w / 2)
    ax.set_xticklabels(configs, fontsize=10)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Class-Conditional GAN vs Original FinnyGAN",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    fig_path = os.path.join(OUT_FIG, "conditional_gan_comparison.png")
    fig.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure saved -> {fig_path}")


if __name__ == "__main__":
    main()
