"""
Statistical Significance Tests: FinnyGAN vs FinBERT-only
========================================================
Runs FinnyGAN and FinBERT-only each with 10 seeds (42-51).
Collects accuracy and weighted-F1, then performs:
  - Paired t-test
  - Wilcoxon signed-rank test
  - Bootstrap 95% CI on the difference (1000 resamples)

Outputs:
  - data/statistical_significance.csv
  - figures/significance_boxplot.png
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
from sklearn.metrics import accuracy_score, f1_score
from scipy import stats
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
SEEDS       = list(range(42, 52))   # 42..51  (10 seeds)
EPOCHS      = 3
LR          = 2e-5
BATCH_SIZE  = 16
GAN_EPOCHS  = 50
NOISE_DIM   = 100
EMBED_DIM   = 768
NUM_LABELS  = 3
N_SYNTH     = 1000
N_BOOTSTRAP = 1000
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


def train_gan(real_embeddings, seed, gan_epochs=GAN_EPOCHS, noise_dim=NOISE_DIM):
    set_seed(seed)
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

            z = torch.randn(bs, noise_dim, device=DEVICE)
            fake = G(z).detach()
            loss_d = criterion(D(real_batch), real_lbl) + criterion(D(fake), fake_lbl)
            opt_d.zero_grad(); loss_d.backward(); opt_d.step()

            z = torch.randn(bs, noise_dim, device=DEVICE)
            fake = G(z)
            loss_g = criterion(D(fake), real_lbl)
            opt_g.zero_grad(); loss_g.backward(); opt_g.step()

    G.eval()
    return G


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

    acc = accuracy_score(all_true, all_preds)
    f1  = f1_score(all_true, all_preds, average="weighted")

    del model
    torch.cuda.empty_cache()
    return acc, f1


# ──────────────────────────── bootstrap CI ─────────────────────
def bootstrap_ci(diffs, n_resamples=N_BOOTSTRAP, alpha=0.05):
    """Bootstrap 95% CI on the mean of paired differences."""
    rng = np.random.RandomState(42)
    boot_means = []
    for _ in range(n_resamples):
        idx = rng.choice(len(diffs), size=len(diffs), replace=True)
        boot_means.append(np.mean(diffs[idx]))
    boot_means = np.sort(boot_means)
    lo = np.percentile(boot_means, 100 * alpha / 2)
    hi = np.percentile(boot_means, 100 * (1 - alpha / 2))
    return lo, hi, np.mean(boot_means)


# ──────────────────────────── plotting ─────────────────────────
def plot_boxplot(finbert_acc, finbert_f1, finnygan_acc, finnygan_f1):
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))

    # Accuracy box plot
    ax = axes[0]
    data = [finbert_acc, finnygan_acc]
    bp = ax.boxplot(data, labels=["FinBERT-only", "FinnyGAN"],
                    patch_artist=True, widths=0.5)
    colors = ["#4C72B0", "#DD8452"]
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    # Overlay individual points
    for i, d in enumerate(data):
        jitter = np.random.RandomState(0).normal(0, 0.02, len(d))
        ax.scatter(np.full(len(d), i + 1) + jitter, d,
                   c="black", s=25, zorder=5, alpha=0.6)
    ax.set_ylabel("Accuracy", fontsize=12)
    ax.set_title("Accuracy (10 seeds)", fontsize=13, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)

    # F1 box plot
    ax2 = axes[1]
    data2 = [finbert_f1, finnygan_f1]
    bp2 = ax2.boxplot(data2, labels=["FinBERT-only", "FinnyGAN"],
                      patch_artist=True, widths=0.5)
    for patch, color in zip(bp2["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    for i, d in enumerate(data2):
        jitter = np.random.RandomState(0).normal(0, 0.02, len(d))
        ax2.scatter(np.full(len(d), i + 1) + jitter, d,
                    c="black", s=25, zorder=5, alpha=0.6)
    ax2.set_ylabel("Weighted F1", fontsize=12)
    ax2.set_title("Weighted F1 (10 seeds)", fontsize=13, fontweight="bold")
    ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    fig_path = os.path.join(OUT_FIG, "significance_boxplot.png")
    fig.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure saved -> {fig_path}")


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

    # Extract embeddings once for GAN training
    print("Extracting FinBERT embeddings ...")
    set_seed(42)
    real_embs = extract_embeddings(train_df["text"].values, tokenizer)

    finbert_accs, finbert_f1s = [], []
    finnygan_accs, finnygan_f1s = [], []
    rows = []

    for seed in SEEDS:
        print(f"\n--- Seed {seed} ---")

        # FinBERT-only
        print("  FinBERT-only ...")
        acc, f1 = finetune_and_evaluate(
            tr_ids, tr_masks, tr_labels,
            te_ids, te_masks, te_labels, seed=seed,
        )
        finbert_accs.append(acc)
        finbert_f1s.append(f1)
        rows.append({"method": "FinBERT-only", "seed": seed, "accuracy": acc, "f1": f1})
        print(f"    Acc={acc:.4f}  F1={f1:.4f}")

        # FinnyGAN
        print("  FinnyGAN ...")
        G = train_gan(real_embs, seed=seed)
        set_seed(seed)
        synth_emb = generate_synthetic_embeddings(G, N_SYNTH)
        synth_lbl = torch.randint(0, NUM_LABELS, (N_SYNTH,))

        acc, f1 = finetune_and_evaluate(
            tr_ids, tr_masks, tr_labels,
            te_ids, te_masks, te_labels, seed=seed,
            extra_embeddings=synth_emb, extra_labels=synth_lbl,
        )
        finnygan_accs.append(acc)
        finnygan_f1s.append(f1)
        rows.append({"method": "FinnyGAN", "seed": seed, "accuracy": acc, "f1": f1})
        print(f"    Acc={acc:.4f}  F1={f1:.4f}")

        del G
        torch.cuda.empty_cache()

    # ─── statistical tests ─────────────────────────────────────
    finbert_accs  = np.array(finbert_accs)
    finbert_f1s   = np.array(finbert_f1s)
    finnygan_accs = np.array(finnygan_accs)
    finnygan_f1s  = np.array(finnygan_f1s)

    test_rows = []
    for metric_name, base, aug in [("accuracy", finbert_accs, finnygan_accs),
                                    ("f1", finbert_f1s, finnygan_f1s)]:
        diffs = aug - base

        # Paired t-test
        t_stat, t_pval = stats.ttest_rel(aug, base)

        # Wilcoxon signed-rank
        try:
            w_stat, w_pval = stats.wilcoxon(aug, base)
        except ValueError:
            w_stat, w_pval = np.nan, np.nan

        # Bootstrap CI
        ci_lo, ci_hi, ci_mean = bootstrap_ci(diffs)

        test_rows.append({
            "metric": metric_name,
            "mean_FinBERT": np.mean(base),
            "std_FinBERT": np.std(base),
            "mean_FinnyGAN": np.mean(aug),
            "std_FinnyGAN": np.std(aug),
            "mean_diff": np.mean(diffs),
            "paired_t_stat": t_stat,
            "paired_t_pval": t_pval,
            "wilcoxon_stat": w_stat,
            "wilcoxon_pval": w_pval,
            "bootstrap_CI_lo": ci_lo,
            "bootstrap_CI_hi": ci_hi,
            "bootstrap_CI_mean": ci_mean,
        })

    # Save seed-level results + statistical tests
    seed_df = pd.DataFrame(rows)
    stat_df = pd.DataFrame(test_rows)

    # Combine into one CSV (seed results first, then summary stats)
    csv_path = os.path.join(OUT_DATA, "statistical_significance.csv")
    with open(csv_path, "w", newline="") as f:
        f.write("# === Seed-level results ===\n")
        seed_df.to_csv(f, index=False)
        f.write("\n# === Statistical tests ===\n")
        stat_df.to_csv(f, index=False)
    print(f"\nResults saved -> {csv_path}")

    # Print summary
    print("\n" + "=" * 70)
    print("STATISTICAL SIGNIFICANCE SUMMARY")
    print("=" * 70)
    for _, row in stat_df.iterrows():
        print(f"\n{row['metric'].upper()}:")
        print(f"  FinBERT-only:  {row['mean_FinBERT']:.4f} +/- {row['std_FinBERT']:.4f}")
        print(f"  FinnyGAN:      {row['mean_FinnyGAN']:.4f} +/- {row['std_FinnyGAN']:.4f}")
        print(f"  Mean diff:     {row['mean_diff']:+.4f}")
        print(f"  Paired t-test: t={row['paired_t_stat']:.4f}, p={row['paired_t_pval']:.6f}")
        print(f"  Wilcoxon:      W={row['wilcoxon_stat']:.1f}, p={row['wilcoxon_pval']:.6f}")
        print(f"  Bootstrap CI:  [{row['bootstrap_CI_lo']:.4f}, {row['bootstrap_CI_hi']:.4f}]")

    # Plot
    plot_boxplot(finbert_accs, finbert_f1s, finnygan_accs, finnygan_f1s)


def generate_synthetic_embeddings(G, n_samples, noise_dim=NOISE_DIM):
    with torch.no_grad():
        z = torch.randn(n_samples, noise_dim, device=DEVICE)
        return G(z).cpu()


if __name__ == "__main__":
    main()
