"""
Ablation Study: FinBERT-only vs FinBERT+RandomAug vs FinnyGAN (full)
====================================================================
Compares three configurations across seeds {42, 43, 44}:
  1. FinBERT-only         -- fine-tune on real data only
  2. FinBERT + Random Aug -- add 1000 random N(0,1) embeddings with random labels
  3. FinnyGAN (full)      -- GAN-generated synthetic embeddings + real data

Also sweeps synthetic sample count {250, 500, 1000, 2000} for FinnyGAN.

Outputs:
  - data/ablation_results.csv
  - figures/ablation_chart.png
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
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SYNTH_COUNTS = [250, 500, 1000, 2000]


# ──────────────────────────── GAN architectures ────────────────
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


def load_data():
    train_df = pd.read_csv(TRAIN_CSV)
    test_df  = pd.read_csv(TEST_CSV)
    return train_df, test_df


def tokenize(texts, tokenizer, max_len=128):
    enc = tokenizer(
        list(texts), padding="max_length", truncation=True,
        max_length=max_len, return_tensors="pt",
    )
    return enc["input_ids"], enc["attention_mask"]


def extract_embeddings(texts, labels, tokenizer, device=DEVICE, batch_size=32):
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
    return torch.cat(all_emb, dim=0), torch.tensor(labels, dtype=torch.long)


def train_gan(real_embeddings, gan_epochs=GAN_EPOCHS, noise_dim=NOISE_DIM):
    """Train Generator + Discriminator on real embeddings. Returns trained G."""
    G = Generator(noise_dim, EMBED_DIM).to(DEVICE)
    D = Discriminator(EMBED_DIM).to(DEVICE)
    opt_g = torch.optim.Adam(G.parameters(), lr=2e-4, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(D.parameters(), lr=2e-4, betas=(0.5, 0.999))
    criterion = nn.BCELoss()

    loader = DataLoader(
        TensorDataset(real_embeddings),
        batch_size=64, shuffle=True, drop_last=True,
    )
    G.train(); D.train()
    for epoch in range(gan_epochs):
        for (real_batch,) in loader:
            real_batch = real_batch.to(DEVICE)
            bs = real_batch.size(0)
            real_lbl = torch.ones(bs, 1, device=DEVICE)
            fake_lbl = torch.zeros(bs, 1, device=DEVICE)

            # Discriminator step
            z = torch.randn(bs, noise_dim, device=DEVICE)
            fake = G(z).detach()
            loss_d = criterion(D(real_batch), real_lbl) + criterion(D(fake), fake_lbl)
            opt_d.zero_grad(); loss_d.backward(); opt_d.step()

            # Generator step
            z = torch.randn(bs, noise_dim, device=DEVICE)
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
    seed, epochs=EPOCHS, lr=LR, batch_size=BATCH_SIZE,
    extra_embeddings=None, extra_labels=None,
):
    """
    Fine-tune BertForSequenceClassification.
    Synthetic embeddings bypass encoder and feed directly into classifier head.
    """
    set_seed(seed)
    model = BertForSequenceClassification.from_pretrained(
        BASE_MODEL, num_labels=NUM_LABELS
    ).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    real_ds = TensorDataset(train_ids, train_masks, train_labels)
    real_loader = DataLoader(real_ds, batch_size=batch_size, shuffle=True)

    synth_loader = None
    if extra_embeddings is not None and extra_labels is not None:
        synth_ds = TensorDataset(extra_embeddings, extra_labels)
        synth_loader = DataLoader(synth_ds, batch_size=batch_size, shuffle=True)

    loss_fn = nn.CrossEntropyLoss()
    model.train()
    for epoch in range(epochs):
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

    # Evaluation
    model.eval()
    test_ds = TensorDataset(test_ids, test_masks, test_labels)
    test_loader = DataLoader(test_ds, batch_size=batch_size)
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


# ──────────────────────────── plotting ─────────────────────────
def plot_ablation(df: pd.DataFrame):
    """Publication-quality grouped bar chart."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Panel A: 3-config comparison (synth_count=1000 for FinnyGAN)
    configs = ["FinBERT-only", "FinBERT+RandomAug", "FinnyGAN"]
    sub = df[
        ((df["config"] == "FinBERT-only") & (df["synth_count"] == 0)) |
        ((df["config"] == "FinBERT+RandomAug") & (df["synth_count"] == 1000)) |
        ((df["config"] == "FinnyGAN") & (df["synth_count"] == 1000))
    ]
    agg = sub.groupby("config")[["accuracy", "f1"]].agg(["mean", "std"])

    x = np.arange(len(configs))
    w = 0.30
    ax = axes[0]
    for i, metric in enumerate(["accuracy", "f1"]):
        means = [agg.loc[c, (metric, "mean")] if c in agg.index else 0 for c in configs]
        stds  = [agg.loc[c, (metric, "std")]  if c in agg.index else 0 for c in configs]
        bars = ax.bar(x + i * w, means, w, yerr=stds, capsize=4,
                       label=metric.capitalize(), edgecolor="black", linewidth=0.5)
        for bar, m_val in zip(bars, means):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                    f"{m_val:.3f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x + w / 2)
    ax.set_xticklabels(configs, fontsize=9)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_title("(a) Ablation: Config Comparison", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.3)

    # Panel B: Synthetic sample-count sweep
    gan_df = df[df["config"] == "FinnyGAN"]
    agg2 = gan_df.groupby("synth_count")[["accuracy", "f1"]].agg(["mean", "std"])

    ax2 = axes[1]
    counts = sorted(gan_df["synth_count"].unique())
    x2 = np.arange(len(counts))
    for i, metric in enumerate(["accuracy", "f1"]):
        means = [agg2.loc[c, (metric, "mean")] for c in counts]
        stds  = [agg2.loc[c, (metric, "std")]  for c in counts]
        ax2.bar(x2 + i * w, means, w, yerr=stds, capsize=4,
                label=metric.capitalize(), edgecolor="black", linewidth=0.5)
    ax2.set_xticks(x2 + w / 2)
    ax2.set_xticklabels([str(c) for c in counts], fontsize=9)
    ax2.set_xlabel("# Synthetic Samples", fontsize=11)
    ax2.set_ylabel("Score", fontsize=11)
    ax2.set_title("(b) FinnyGAN: Sample-Count Sweep", fontsize=12, fontweight="bold")
    ax2.legend(fontsize=9)
    ax2.set_ylim(0, 1.05)
    ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    fig_path = os.path.join(OUT_FIG, "ablation_chart.png")
    fig.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure saved -> {fig_path}")


# ──────────────────────────── main ─────────────────────────────
def main():
    print(f"Device: {DEVICE}")
    train_df, test_df = load_data()
    tokenizer = BertTokenizer.from_pretrained(BASE_MODEL)

    tr_ids, tr_masks = tokenize(train_df["text"], tokenizer)
    tr_labels = torch.tensor(train_df["label"].values, dtype=torch.long)
    te_ids, te_masks = tokenize(test_df["text"], tokenizer)
    te_labels = torch.tensor(test_df["label"].values, dtype=torch.long)

    results = []

    for seed in SEEDS:
        print(f"\n{'='*60}\nSeed {seed}\n{'='*60}")

        # 1. FinBERT-only
        print("  -> FinBERT-only ...")
        set_seed(seed)
        m = finetune_and_evaluate(
            tr_ids, tr_masks, tr_labels,
            te_ids, te_masks, te_labels, seed=seed,
        )
        results.append({"config": "FinBERT-only", "seed": seed, "synth_count": 0, **m})
        print(f"    Acc={m['accuracy']:.4f}  F1={m['f1']:.4f}")

        # 2. FinBERT + Random Aug
        print("  -> FinBERT + Random Aug ...")
        set_seed(seed)
        rand_emb = torch.randn(1000, EMBED_DIM)
        rand_lbl = torch.randint(0, NUM_LABELS, (1000,))
        m = finetune_and_evaluate(
            tr_ids, tr_masks, tr_labels,
            te_ids, te_masks, te_labels, seed=seed,
            extra_embeddings=rand_emb, extra_labels=rand_lbl,
        )
        results.append({"config": "FinBERT+RandomAug", "seed": seed, "synth_count": 1000, **m})
        print(f"    Acc={m['accuracy']:.4f}  F1={m['f1']:.4f}")

        # 3. FinnyGAN (full) -- sweep synthetic counts
        print("  -> Extracting FinBERT embeddings for GAN training ...")
        set_seed(seed)
        real_embs, real_lbls = extract_embeddings(
            train_df["text"].values, train_df["label"].values, tokenizer
        )

        print("  -> Training GAN ...")
        set_seed(seed)
        G = train_gan(real_embs, gan_epochs=GAN_EPOCHS)

        for n_synth in SYNTH_COUNTS:
            print(f"  -> FinnyGAN (n_synth={n_synth}) ...")
            set_seed(seed)
            synth_emb = generate_synthetic(G, n_synth)
            synth_lbl = torch.randint(0, NUM_LABELS, (n_synth,))

            m = finetune_and_evaluate(
                tr_ids, tr_masks, tr_labels,
                te_ids, te_masks, te_labels, seed=seed,
                extra_embeddings=synth_emb, extra_labels=synth_lbl,
            )
            results.append({"config": "FinnyGAN", "seed": seed, "synth_count": n_synth, **m})
            print(f"    Acc={m['accuracy']:.4f}  F1={m['f1']:.4f}")

        del G
        torch.cuda.empty_cache()

    df = pd.DataFrame(results)
    csv_path = os.path.join(OUT_DATA, "ablation_results.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nResults saved -> {csv_path}")
    plot_ablation(df)


if __name__ == "__main__":
    main()
