"""
Computational Efficiency Comparison for Reviewer M4
=====================================================
Measures wall-clock time, peak GPU/CPU memory, and throughput for:
  1. FinBERT-only    (baseline, no augmentation)
  2. SMOTE           (CPU-bound)
  3. Mixup           (CPU-bound)
  4. VAE             (GPU if available)
  5. FinnyGAN (ours) (GPU-accelerated)

Each method timed over 3 seeds on the FiQA training set.

Outputs:
  Results CSV -> E:/Research-8177/FinnyGAN_Review1/data/compute_efficiency.csv
  Bar chart   -> E:/Research-8177/FinnyGAN_Review1/figures/compute_efficiency.png
  LaTeX table (stdout)
"""

import os, time, warnings, gc, platform, sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")

from torch.utils.data import DataLoader, TensorDataset
from transformers import BertTokenizer, BertModel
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
FIQA_TRAIN = r"E:\Research-8177\fiqa_train.csv"
OUT_CSV    = r"E:\Research-8177\FinnyGAN_Review1\data\compute_efficiency.csv"
OUT_FIG    = r"E:\Research-8177\FinnyGAN_Review1\figures\compute_efficiency.png"
os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
os.makedirs(os.path.dirname(OUT_FIG), exist_ok=True)

FINBERT_MODEL = "yiyanghkust/finbert-tone"
SEEDS         = [42, 43, 44]
N_SYNTHETIC   = 1000
EMBED_DIM     = 768
NOISE_DIM     = 100
GAN_EPOCHS    = 50
VAE_LATENT    = 128
VAE_EPOCHS    = 30
BATCH_SIZE    = 32

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")
print(f"Platform: {platform.platform()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

LABEL_MAP = {"neutral": 0, "positive": 1, "negative": 2}


# ─────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────
def load_fiqa_train():
    df        = pd.read_csv(FIQA_TRAIN)
    text_col  = "sentence" if "sentence" in df.columns else df.columns[0]
    label_col = "label"    if "label"    in df.columns else df.columns[1]
    texts  = df[text_col].tolist()
    labels = [
        LABEL_MAP.get(str(l).strip().lower(), int(l))
        if str(l).strip().lower() in LABEL_MAP else int(l)
        for l in df[label_col].tolist()
    ]
    return texts, np.array(labels)


def get_gpu_memory_mb():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        return torch.cuda.max_memory_allocated() / 1e6
    return 0.0


def reset_gpu_memory():
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()
    gc.collect()


def extract_embeddings(texts, tokenizer, model, batch_size=32):
    model.eval()
    all_embs = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        enc   = tokenizer(batch, truncation=True, max_length=128,
                          padding="max_length", return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            out = model(**enc, output_hidden_states=True)
            emb = out.hidden_states[-1][:, 0, :]
        all_embs.append(emb.cpu().numpy())
    return np.vstack(all_embs)


# ─────────────────────────────────────────────────────────────
# AUGMENTATION METHODS (timing targets)
# ─────────────────────────────────────────────────────────────

def time_smote(train_embs, train_labels, seed):
    """Pure CPU — SMOTE in embedding space."""
    if _HAS_IMBLEARN:
        unique, counts = np.unique(train_labels, return_counts=True)
        max_count = max(counts) + (N_SYNTHETIC // len(unique))
        strategy  = {cls: max_count for cls in unique}
        sm = _SMOTE(sampling_strategy=strategy, random_state=seed, k_neighbors=5)
        t0 = time.perf_counter()
        sm.fit_resample(train_embs, train_labels)
        return time.perf_counter() - t0, 0.0
    else:
        rng = np.random.default_rng(seed)
        n   = len(train_embs)
        t0  = time.perf_counter()
        n_per = N_SYNTHETIC // len(np.unique(train_labels))
        for cls in np.unique(train_labels):
            cls_embs = train_embs[train_labels == cls]
            k = min(5, len(cls_embs) - 1)
            for _ in range(n_per):
                idx    = rng.integers(0, len(cls_embs))
                anchor = cls_embs[idx]
                dists  = np.linalg.norm(cls_embs - anchor, axis=1)
                dists[idx] = np.inf
                nn_idx = np.argsort(dists)[:k]
                chosen = cls_embs[rng.choice(nn_idx)]
                lam    = rng.random()
                _      = lam * anchor + (1 - lam) * chosen
        return time.perf_counter() - t0, 0.0


def time_mixup(train_embs, train_labels, seed, alpha=0.4):
    """Pure CPU — Mixup interpolation."""
    rng = np.random.default_rng(seed)
    n   = len(train_embs)
    t0  = time.perf_counter()
    for _ in range(N_SYNTHETIC):
        i, j  = rng.integers(0, n, size=2)
        lam   = rng.beta(alpha, alpha)
        _     = lam * train_embs[i] + (1 - lam) * train_embs[j]
    return time.perf_counter() - t0, 0.0


def time_vae(train_embs, train_labels, seed):
    """VAE training + generation. GPU if available."""
    torch.manual_seed(seed)
    reset_gpu_memory()

    class VAE(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc   = nn.Sequential(nn.Linear(EMBED_DIM,512),nn.ReLU(),
                                       nn.Linear(512,256),nn.ReLU())
            self.mu_l  = nn.Linear(256, VAE_LATENT)
            self.lv_l  = nn.Linear(256, VAE_LATENT)
            self.dec   = nn.Sequential(nn.Linear(VAE_LATENT,256),nn.ReLU(),
                                       nn.Linear(256,512),nn.ReLU(),
                                       nn.Linear(512,EMBED_DIM))
        def forward(self, x):
            h  = self.enc(x)
            mu = self.mu_l(h); lv = self.lv_l(h)
            z  = mu + torch.exp(0.5*lv)*torch.randn_like(mu)
            return self.dec(z), mu, lv

    t0 = time.perf_counter()
    for cls in np.unique(train_labels):
        cls_embs = train_embs[train_labels == cls]
        tensor   = torch.tensor(cls_embs, dtype=torch.float32).to(DEVICE)
        vae = VAE().to(DEVICE)
        opt = torch.optim.Adam(vae.parameters(), lr=1e-3)
        loader = DataLoader(TensorDataset(tensor), batch_size=BATCH_SIZE, shuffle=True)
        vae.train()
        for _ in range(VAE_EPOCHS):
            for (b,) in loader:
                opt.zero_grad()
                r, mu, lv = vae(b)
                loss = nn.functional.mse_loss(r,b,reduction="sum") + \
                       -0.5*torch.sum(1+lv-mu.pow(2)-lv.exp())
                loss.backward(); opt.step()
        vae.eval()
        n_per = N_SYNTHETIC // len(np.unique(train_labels))
        with torch.no_grad():
            z = torch.randn(n_per, VAE_LATENT).to(DEVICE)
            _ = vae.dec(z).cpu()
    elapsed = time.perf_counter() - t0
    gpu_mb  = get_gpu_memory_mb()
    return elapsed, gpu_mb


def time_gan(train_embs, train_labels, seed):
    """GAN training + generation. GPU-accelerated."""
    torch.manual_seed(seed)
    reset_gpu_memory()

    class Generator(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(NOISE_DIM,512),nn.LeakyReLU(0.2),
                                     nn.Linear(512,1024),nn.LeakyReLU(0.2),
                                     nn.Linear(1024,EMBED_DIM))
        def forward(self, z): return self.net(z)

    class Discriminator(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(EMBED_DIM,512),nn.LeakyReLU(0.2),
                                     nn.Linear(512,256),nn.LeakyReLU(0.2),
                                     nn.Linear(256,1),nn.Sigmoid())
        def forward(self, x): return self.net(x)

    bce = nn.BCELoss()
    t0  = time.perf_counter()
    for cls in np.unique(train_labels):
        cls_embs = train_embs[train_labels == cls]
        tensor   = torch.tensor(cls_embs, dtype=torch.float32).to(DEVICE)
        G = Generator().to(DEVICE)
        D = Discriminator().to(DEVICE)
        oG = torch.optim.Adam(G.parameters(), lr=2e-4, betas=(0.5,0.999))
        oD = torch.optim.Adam(D.parameters(), lr=2e-4, betas=(0.5,0.999))
        loader = DataLoader(TensorDataset(tensor), batch_size=BATCH_SIZE,
                            shuffle=True, drop_last=True)
        for _ in range(GAN_EPOCHS):
            for (rb,) in loader:
                bs = rb.size(0)
                oD.zero_grad()
                z = torch.randn(bs,NOISE_DIM).to(DEVICE)
                f = G(z).detach()
                l = bce(D(rb),torch.ones(bs,1).to(DEVICE)) + \
                    bce(D(f), torch.zeros(bs,1).to(DEVICE))
                l.backward(); oD.step()
                oG.zero_grad()
                z  = torch.randn(bs,NOISE_DIM).to(DEVICE)
                lg = bce(D(G(z)),torch.ones(bs,1).to(DEVICE))
                lg.backward(); oG.step()
        G.eval()
        n_per = N_SYNTHETIC // len(np.unique(train_labels))
        with torch.no_grad():
            z = torch.randn(n_per, NOISE_DIM).to(DEVICE)
            _ = G(z).cpu()
    elapsed = time.perf_counter() - t0
    gpu_mb  = get_gpu_memory_mb()
    return elapsed, gpu_mb


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\nLoading FiQA training data...")
    train_texts, train_labels = load_fiqa_train()
    print(f"  {len(train_texts)} training samples, "
          f"classes: {dict(zip(*np.unique(train_labels, return_counts=True)))}")

    print("\nExtracting FinBERT embeddings (one-time)...")
    tokenizer = BertTokenizer.from_pretrained(FINBERT_MODEL)
    encoder   = BertModel.from_pretrained(FINBERT_MODEL).to(DEVICE)
    t_emb0    = time.perf_counter()
    train_embs = extract_embeddings(train_texts, tokenizer, encoder)
    emb_time   = time.perf_counter() - t_emb0
    print(f"  Embedding extraction: {emb_time:.1f}s  shape={train_embs.shape}")
    encoder.cpu(); del encoder; torch.cuda.empty_cache()

    # ── Benchmark each method ─────────────────────────────────
    benchmark = {
        "FinBERT-only (no aug)": lambda te, tl, s: (0.0, 0.0),
        "SMOTE (CPU)":           lambda te, tl, s: time_smote(te, tl, s),
        "Mixup (CPU)":           lambda te, tl, s: time_mixup(te, tl, s),
        "VAE (GPU)":             lambda te, tl, s: time_vae(te, tl, s),
        "FinnyGAN (GPU, ours)":  lambda te, tl, s: time_gan(te, tl, s),
    }

    records = []
    for method_name, bench_fn in benchmark.items():
        times, gpus = [], []
        for seed in SEEDS:
            print(f"  {method_name} | seed={seed}", end=" ... ", flush=True)
            elapsed, gpu_mb = bench_fn(train_embs.copy(), train_labels.copy(), seed)
            times.append(elapsed)
            gpus.append(gpu_mb)
            print(f"{elapsed:.2f}s  peak_gpu={gpu_mb:.0f}MB")
        records.append({
            "method":       method_name,
            "mean_time_s":  round(np.mean(times), 2),
            "std_time_s":   round(np.std(times),  2),
            "mean_gpu_mb":  round(np.mean(gpus),  1),
            "uses_gpu":     "GPU" in method_name,
            "overhead_vs_baseline_pct": None,  # filled below
        })

    # ── Compute overhead % vs FinBERT-only ───────────────────
    df = pd.DataFrame(records)
    baseline_time = df.loc[df["method"].str.contains("FinBERT-only"), "mean_time_s"].values[0]
    if baseline_time == 0:
        baseline_time = 1e-3   # avoid div-by-zero
    df["overhead_vs_baseline_pct"] = (
        (df["mean_time_s"] - baseline_time) / (emb_time + baseline_time) * 100
    ).round(1)

    df.to_csv(OUT_CSV, index=False)
    print(f"\nResults saved -> {OUT_CSV}")
    print("\n--- Efficiency Summary -------------------------------")
    print(df[["method","mean_time_s","std_time_s","mean_gpu_mb","overhead_vs_baseline_pct"]].to_string(index=False))

    # ── Plot ─────────────────────────────────────────────────
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Computational Efficiency of Augmentation Methods (FiQA train set, 3 seeds)",
                 fontsize=11, fontweight="bold")

    colors = {
        "FinBERT-only (no aug)": "#6c757d",
        "SMOTE (CPU)":           "#0077b6",
        "Mixup (CPU)":           "#00b4d8",
        "VAE (GPU)":             "#90e0ef",
        "FinnyGAN (GPU, ours)":  "#d62828",
    }
    methods = df["method"].tolist()
    x       = np.arange(len(methods))
    bar_cols = [colors.get(m, "#aaa") for m in methods]

    # Training time
    bars1 = ax1.bar(x, df["mean_time_s"], color=bar_cols,
                    yerr=df["std_time_s"], capsize=4, edgecolor="white")
    ax1.set_xticks(x); ax1.set_xticklabels(methods, rotation=22, ha="right", fontsize=8)
    ax1.set_ylabel("Augmentation Time (seconds)")
    ax1.set_title("Wall-Clock Augmentation Time")
    for bar, val in zip(bars1, df["mean_time_s"]):
        ax1.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.3,
                 f"{val:.1f}s", ha="center", va="bottom", fontsize=8)

    # GPU memory
    bars2 = ax2.bar(x, df["mean_gpu_mb"], color=bar_cols, edgecolor="white")
    ax2.set_xticks(x); ax2.set_xticklabels(methods, rotation=22, ha="right", fontsize=8)
    ax2.set_ylabel("Peak GPU Memory (MB)")
    ax2.set_title("Peak GPU Memory Usage")
    for bar, val in zip(bars2, df["mean_gpu_mb"]):
        label = f"{val:.0f}MB" if val > 0 else "CPU"
        ax2.text(bar.get_x()+bar.get_width()/2, max(bar.get_height(), 5)+1,
                 label, ha="center", va="bottom", fontsize=8)

    # Annotation: GPU vs CPU
    ax1.annotate("CPU-bound\n(no GPU)", xy=(1, df.loc[1,"mean_time_s"]),
                 xytext=(1.5, df["mean_time_s"].max()*0.8),
                 arrowprops=dict(arrowstyle="->", color="gray"),
                 fontsize=8, color="gray")

    plt.tight_layout()
    plt.savefig(OUT_FIG, dpi=150, bbox_inches="tight")
    print(f"Figure saved -> {OUT_FIG}")

    # ── LaTeX table ───────────────────────────────────────────
    print("\n--- LaTeX table snippet --------------------------------")
    print(r"\begin{table}[!htbp]")
    print(r"\centering")
    print(r"\caption{Computational efficiency of augmentation strategies. "
          r"Augmentation time measured on FiQA training set (mean $\pm$ std, 3 seeds). "
          r"CPU methods cannot leverage GPU acceleration; FinnyGAN trains entirely on GPU.}")
    print(r"\label{tab:compute_efficiency}")
    print(r"\small")
    print(r"\begin{tabular}{lcccc}")
    print(r"\hline")
    print(r"\textbf{Method} & \textbf{Processor} & \textbf{Aug Time (s)} & "
          r"\textbf{Peak GPU (MB)} & \textbf{Overhead (\%)} \\")
    print(r"\hline")
    for _, row in df.iterrows():
        proc   = "GPU" if row["uses_gpu"] else "CPU"
        prefix = r"\textbf{" if "FinnyGAN" in row["method"] else ""
        suffix = r"}"        if "FinnyGAN" in row["method"] else ""
        gpu_str = f"{row['mean_gpu_mb']:.0f}" if row["uses_gpu"] else "---"
        ovhd    = f"{row['overhead_vs_baseline_pct']:.1f}" if row["overhead_vs_baseline_pct"] else "0.0"
        print(f"{prefix}{row['method']}{suffix} & {proc} & "
              f"{row['mean_time_s']:.2f} $\\pm$ {row['std_time_s']:.2f} & "
              f"{gpu_str} & {ovhd} \\\\")
    print(r"\hline")
    print(r"\multicolumn{5}{l}{\small Embedding extraction (shared): "
          f"{emb_time:.1f}s on GPU.}}")
    print(r"\end{tabular}")
    print(r"\end{table}")

    print("\nDone.")
