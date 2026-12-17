"""
FinnyGAN Consolidated Financial Sentiment Corpus Suite (Algorithm 1)
==================================================================
Runs all clean, zero-overlap Consolidated Corpus (3,362 train / 483 val / 960 test)
experiments strictly under Algorithm 1 (Paradigm A: Frozen aligned yiyanghkust/finbert-tone
[CLS] embeddings + 2-layer MLP head 768->256->3, lr=2e-5, 3 epochs, batch_size=16).

Produces verified CSVs & 300 DPI figures inside data/ and figures/:
  - Table 6: augmentation_baselines_clean.csv (+ summary)
  - Table 7: compute_efficiency_clean.csv (+ summary) & compute_efficiency.png
  - Table 8: ablation_clean.csv (+ summary) & ablation_chart.png
  - Table 9: conditional_clean.csv (+ summary, 3-seed & 10-seed) & conditional_gan_comparison.png
  - Tables 10 & 11: error_analysis_clean.csv, qualitative_examples_clean.csv & error_analysis.png
  - Table 12: statistical_significance_clean.csv (+ summary) & significance_boxplot.png
"""

import gc
import os
import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
import finnygan_core as fc

try:
    from imblearn.over_sampling import SMOTE as _SMOTE
    HAS_IMBLEARN = True
except ImportError:
    HAS_IMBLEARN = False

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(BASE_DIR, "data")
FIG_DIR = os.path.join(BASE_DIR, "figures")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

SEEDS_3 = [42, 43, 44]
SEEDS_10 = list(range(42, 52))
SYNTH_SWEEP = [250, 500, 1000, 2000]
N_OPT = 1000
N_BOOTSTRAP = 1000
LABELS_ORDER = ["Negative", "Neutral", "Positive"]


class VAE(nn.Module):
    def __init__(self, input_dim: int = fc.EMBED_DIM, latent_dim: int = 128):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 512), nn.ReLU(),
            nn.Linear(512, 256), nn.ReLU(),
        )
        self.mu = nn.Linear(256, latent_dim)
        self.lv = nn.Linear(256, latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 256), nn.ReLU(),
            nn.Linear(256, 512), nn.ReLU(),
            nn.Linear(512, input_dim),
        )

    def forward(self, x):
        h = self.encoder(x)
        mu, lv = self.mu(h), self.lv(h)
        std = torch.exp(0.5 * lv)
        z = mu + torch.randn_like(std) * std
        return self.decoder(z), mu, lv


def proportional_per_class_budget(y_np: np.ndarray, n_total: int):
    counts = np.bincount(y_np, minlength=fc.NUM_LABELS)
    fracs = counts / counts.sum()
    per_cls = {c: max(1, int(round(n_total * fracs[c]))) for c in range(fc.NUM_LABELS)}
    per_cls[int(np.argmax(counts))] += n_total - sum(per_cls.values())
    return per_cls


def smote_augment(train_embs_np: np.ndarray, train_y_np: np.ndarray, n_synth: int, seed: int):
    if not HAS_IMBLEARN:
        raise RuntimeError("imbalanced-learn is required for SMOTE baseline.")
    per_cls = proportional_per_class_budget(train_y_np, n_synth)
    counts = np.bincount(train_y_np, minlength=fc.NUM_LABELS)
    strategy = {c: int(counts[c]) + per_cls[c] for c in range(fc.NUM_LABELS)}
    sm = _SMOTE(sampling_strategy=strategy, random_state=seed, k_neighbors=5)
    ae, ay = sm.fit_resample(train_embs_np, train_y_np)
    return torch.tensor(ae, dtype=torch.float32), torch.tensor(ay, dtype=torch.long)


def mixup_augment(train_embs_np: np.ndarray, train_y_np: np.ndarray, n_synth: int, seed: int, alpha: float = 0.4):
    rng = np.random.default_rng(seed)
    n = len(train_embs_np)
    i = rng.integers(0, n, size=n_synth)
    j = rng.integers(0, n, size=n_synth)
    lam = rng.beta(alpha, alpha, size=(n_synth, 1)).astype(np.float32)
    synth_e = lam * train_embs_np[i] + (1.0 - lam) * train_embs_np[j]
    synth_y = np.where(lam[:, 0] >= 0.5, train_y_np[i], train_y_np[j])
    ae = np.vstack([train_embs_np, synth_e])
    ay = np.concatenate([train_y_np, synth_y])
    return torch.tensor(ae, dtype=torch.float32), torch.tensor(ay, dtype=torch.long)


def vae_augment(train_embs_t: torch.Tensor, train_y_np: np.ndarray, n_synth: int, seed: int, device, epochs: int = 30):
    fc.set_seed(seed)
    per_cls = proportional_per_class_budget(train_y_np, n_synth)
    aug_e, aug_y = [train_embs_t], [torch.tensor(train_y_np, dtype=torch.long)]
    for c in range(fc.NUM_LABELS):
        cls_t = train_embs_t[train_y_np == c].to(device)
        vae = VAE(fc.EMBED_DIM, 128).to(device)
        opt = torch.optim.Adam(vae.parameters(), lr=1e-3)
        loader = DataLoader(TensorDataset(cls_t), batch_size=32, shuffle=True)
        vae.train()
        for _ in range(epochs):
            for (xb,) in loader:
                opt.zero_grad()
                rec, mu, lv = vae(xb)
                loss = nn.functional.mse_loss(rec, xb, reduction="sum") - 0.5 * torch.sum(1 + lv - mu.pow(2) - lv.exp())
                loss.backward()
                opt.step()
        vae.eval()
        with torch.no_grad():
            z = torch.randn(per_cls[c], 128, device=device)
            aug_e.append(vae.decoder(z).cpu())
            aug_y.append(torch.full((per_cls[c],), c, dtype=torch.long))
        del vae
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return torch.cat(aug_e, 0), torch.cat(aug_y, 0)


def reset_peak_gpu(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()
    gc.collect()


def peak_gpu_mb(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
        return torch.cuda.max_memory_allocated() / 1e6
    return 0.0


def bootstrap_ci(diffs: np.ndarray, n_resamples: int = N_BOOTSTRAP, alpha: float = 0.05):
    rng = np.random.RandomState(42)
    boot = np.empty(n_resamples, dtype=float)
    n = len(diffs)
    for k in range(n_resamples):
        idx = rng.choice(n, size=n, replace=True)
        boot[k] = np.mean(diffs[idx])
    lo = float(np.percentile(boot, 100 * alpha / 2))
    hi = float(np.percentile(boot, 100 * (1 - alpha / 2)))
    return lo, hi, float(np.mean(boot))


def save_bar_comparison(df, group_col, order, title, out_path):
    agg = df.groupby(group_col)[["test_acc", "test_f1"]].agg(["mean", "std"])
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    x = np.arange(len(order))
    w = 0.34
    for i, (m_col, label, color) in enumerate([
        ("test_acc", "Accuracy", "#4C72B0"),
        ("test_f1", "Weighted-F1", "#55A868"),
    ]):
        means = [agg.loc[c, (m_col, "mean")] for c in order]
        stds = [agg.loc[c, (m_col, "std")] for c in order]
        bars = ax.bar(x + i * w, means, w, yerr=stds, capsize=4, label=label, color=color, edgecolor="black", linewidth=0.6)
        for b, val in zip(bars, means):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.004, f"{val:.4f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x + w / 2)
    ax.set_xticklabels(order, fontsize=9, rotation=12, ha="right")
    ax.set_ylabel("Score", fontsize=11)
    ax.set_title(title, fontsize=12, fontweight="bold")
    lo = max(0.75, float(df["test_f1"].min()) - 0.03)
    hi = min(0.92, float(df["test_acc"].max()) + 0.03)
    ax.set_ylim(lo, hi)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    t_start = time.time()
    device = fc.get_device()
    print(f"Stage 2 Device: {device}", flush=True)

    tr_df = pd.read_csv(os.path.join(DATA_DIR, "consolidated_train.csv"))
    va_df = pd.read_csv(os.path.join(DATA_DIR, "consolidated_val.csv"))
    te_df = pd.read_csv(os.path.join(DATA_DIR, "consolidated_test.csv"))

    tok = fc.load_tokenizer()
    fc.set_seed(42)

    # Measure exact training embedding extraction time cleanly
    reset_peak_gpu(device)
    t_ext0 = time.perf_counter()
    tr_emb = fc.extract_cls_embeddings(tr_df["text"].values, tok, device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    extract_time_s = time.perf_counter() - t_ext0
    extract_vram_mb = peak_gpu_mb(device)

    va_emb = fc.extract_cls_embeddings(va_df["text"].values, tok, device)
    te_emb = fc.extract_cls_embeddings(te_df["text"].values, tok, device)
    tr_np = tr_emb.numpy()
    tr_y = tr_df["label"].values.astype(int)
    va_y = va_df["label"].values.astype(int)
    te_y = te_df["label"].values.astype(int)
    tr_yt = torch.tensor(tr_y, dtype=torch.long)

    print(f"Extracted Consolidated splits: train={tr_emb.shape} ({extract_time_s:.2f}s, peak VRAM={extract_vram_mb:.1f}MB), val={va_emb.shape}, test={te_emb.shape}", flush=True)

    # =========================================================================
    # 1. SOLO COMPUTATIONAL EFFICIENCY BENCHMARK (Table 7, Seeds 42-44, N=1000)
    # =========================================================================
    print("\n--- [1/6] Running Table 7: Solo Compute & VRAM Benchmark ---", flush=True)
    eff_rows = []
    for method in ["FinBERT-only", "SMOTE", "Mixup", "VAE", "FinnyGAN-CC"]:
        for seed in SEEDS_3:
            reset_peak_gpu(device)
            t0 = time.perf_counter()
            if method == "FinBERT-only":
                vram = 0.0
            elif method == "SMOTE":
                _ = smote_augment(tr_np, tr_y, N_OPT, seed)
                vram = 0.0
            elif method == "Mixup":
                _ = mixup_augment(tr_np, tr_y, N_OPT, seed)
                vram = 0.0
            elif method == "VAE":
                _ = vae_augment(tr_emb, tr_y, N_OPT, seed, device)
                vram = peak_gpu_mb(device)
            elif method == "FinnyGAN-CC":
                gens = fc.train_class_conditional_generators(tr_emb, tr_y, seed, device)
                _ = fc.sample_class_conditional(gens, tr_y, N_OPT, seed, device)
                vram = peak_gpu_mb(device)
                del gens
            elapsed = time.perf_counter() - t0
            eff_rows.append({
                "method": method,
                "seed": seed,
                "processor": "GPU" if method in ["VAE", "FinnyGAN-CC"] else ("CPU" if method != "FinBERT-only" else "None"),
                "aug_time_s": elapsed,
                "peak_gpu_mb": vram,
                "extract_time_s": extract_time_s,
                "overhead_pct": (elapsed / extract_time_s) * 100.0,
            })

    eff_df = pd.DataFrame(eff_rows)
    eff_df.to_csv(os.path.join(DATA_DIR, "compute_efficiency_clean.csv"), index=False)
    eff_sum = eff_df.groupby(["method", "processor"]).agg(
        aug_time_mean=("aug_time_s", "mean"),
        aug_time_std=("aug_time_s", "std"),
        peak_gpu_mb=("peak_gpu_mb", "max"),
        overhead_pct=("overhead_pct", "mean"),
    ).reset_index()
    eff_sum.to_csv(os.path.join(DATA_DIR, "compute_efficiency_clean_summary.csv"), index=False)
    print(eff_sum.to_string(index=False), flush=True)

    # Plot Table 7 Figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    order_t7 = ["FinBERT-only", "Mixup", "SMOTE", "VAE", "FinnyGAN-CC"]
    e_sub = eff_sum.set_index("method").loc[order_t7]
    colors_t7 = ["#6c757d", "#00b4d8", "#0077b6", "#90e0ef", "#d62828"]
    bars1 = ax1.bar(order_t7, e_sub["aug_time_mean"], yerr=e_sub["aug_time_std"], capsize=4, color=colors_t7, edgecolor="black", linewidth=0.6)
    ax1.set_title("(a) Augmentation Wall-Clock Time (N=1,000)", fontweight="bold")
    ax1.set_ylabel("Seconds (lower is faster)")
    ax1.grid(axis="y", alpha=0.3)
    for b, v in zip(bars1, e_sub["aug_time_mean"]):
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.5, f"{v:.2f}s", ha="center", va="bottom", fontsize=8)
    bars2 = ax2.bar(["VAE", "FinnyGAN-CC"], e_sub.loc[["VAE", "FinnyGAN-CC"], "peak_gpu_mb"], color=["#90e0ef", "#d62828"], edgecolor="black", linewidth=0.6, width=0.5)
    ax2.set_title("(b) Peak GPU Memory Allocation (MB)", fontweight="bold")
    ax2.set_ylabel("Peak VRAM (MB)")
    ax2.grid(axis="y", alpha=0.3)
    for b, v in zip(bars2, e_sub.loc[["VAE", "FinnyGAN-CC"], "peak_gpu_mb"]):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.5, f"{v:.1f} MB", ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "compute_efficiency_clean.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # 2. TRAIN CACHED GANs ONCE PER SEED (SEEDS 42..51) FOR CONSISTENCY
    # =========================================================================
    print("\n--- [2/6] Training Cached CC-GANs & Unconditional GANs (Seeds 42..51) ---", flush=True)
    cc_gens_cache = {}
    rl_synth_cache = {}
    for seed in SEEDS_10:
        cc_gens_cache[seed] = fc.train_class_conditional_generators(tr_emb, tr_y, seed, device)
        rl_synth_cache[seed] = fc.train_unconditional_and_sample(tr_emb, N_OPT, seed, device)
    print(f"All 10 seeds of CC and RL GANs cached.", flush=True)

    # =========================================================================
    # 3. AUGMENTATION BASELINES COMPARISON (Table 6, Seeds 42-44, N=1000)
    # =========================================================================
    print("\n--- [3/6] Running Table 6: Augmentation Baselines (Seeds 42-44, N=1000) ---", flush=True)
    t6_rows = []
    for method in ["FinBERT-only", "SMOTE", "Mixup", "VAE", "FinnyGAN-CC"]:
        for seed in SEEDS_3:
            fc.set_seed(seed)
            if method == "FinBERT-only":
                xe, xy = tr_emb, tr_yt
            elif method == "SMOTE":
                xe, xy = smote_augment(tr_np, tr_y, N_OPT, seed)
            elif method == "Mixup":
                xe, xy = mixup_augment(tr_np, tr_y, N_OPT, seed)
            elif method == "VAE":
                xe, xy = vae_augment(tr_emb, tr_y, N_OPT, seed, device)
            else:
                se, sy, _ = fc.sample_class_conditional(cc_gens_cache[seed], tr_y, N_OPT, seed, device)
                xe, xy = torch.cat([tr_emb, se], 0), torch.cat([tr_yt, sy], 0)

            vm, tm, _, _ = fc.train_eval_frozen_mlp(xe, xy, va_emb, va_y, te_emb, te_y, seed=seed, device=device)
            t6_rows.append({
                "method": method, "seed": seed, "n_synth": 0 if method == "FinBERT-only" else N_OPT,
                "val_acc": vm["accuracy"], "val_f1": vm["f1"],
                "test_acc": tm["accuracy"], "test_prec": tm["precision"], "test_rec": tm["recall"], "test_f1": tm["f1"],
            })
    t6_df = pd.DataFrame(t6_rows)
    t6_df.to_csv(os.path.join(DATA_DIR, "augmentation_baselines_clean.csv"), index=False)
    t6_sum = t6_df.groupby("method")[["val_acc", "val_f1", "test_acc", "test_prec", "test_rec", "test_f1"]].agg(["mean", "std"])
    t6_sum.columns = [f"{a}_{b}" for a, b in t6_sum.columns]
    t6_sum = t6_sum.reset_index()
    t6_sum.to_csv(os.path.join(DATA_DIR, "augmentation_baselines_clean_summary.csv"), index=False)
    print(t6_sum.to_string(index=False), flush=True)
    save_bar_comparison(
        t6_df, "method", ["FinBERT-only", "SMOTE", "Mixup", "VAE", "FinnyGAN-CC"],
        "Augmentation Baselines on Clean Consolidated Corpus (Seeds 42-44, N=1,000)",
        os.path.join(FIG_DIR, "augmentation_baselines_clean.png"),
    )

    # =========================================================================
    # 4. ABLATION STUDY (Table 8, Seeds 42-44, Sweep 250/500/1000/2000)
    # =========================================================================
    print("\n--- [4/6] Running Table 8: Ablation Study & Sample-Count Sweep ---", flush=True)
    t8_rows = []
    for seed in SEEDS_3:
        # 1. FinBERT-only
        vm, tm, _, _ = fc.train_eval_frozen_mlp(tr_emb, tr_yt, va_emb, va_y, te_emb, te_y, seed=seed, device=device)
        t8_rows.append({"config": "FinBERT-only", "seed": seed, "n_synth": 0, "val_acc": vm["accuracy"], "val_f1": vm["f1"], "test_acc": tm["accuracy"], "test_prec": tm["precision"], "test_rec": tm["recall"], "test_f1": tm["f1"]})

        # 2. RandomAug (250 & 1000)
        for n_rand in [250, 1000]:
            fc.set_seed(seed)
            re_emb = torch.randn(n_rand, fc.EMBED_DIM)
            re_lbl = torch.randint(0, fc.NUM_LABELS, (n_rand,), dtype=torch.long)
            vm, tm, _, _ = fc.train_eval_frozen_mlp(torch.cat([tr_emb, re_emb], 0), torch.cat([tr_yt, re_lbl], 0), va_emb, va_y, te_emb, te_y, seed=seed, device=device)
            t8_rows.append({"config": f"FinBERT+RandomAug ({n_rand})", "seed": seed, "n_synth": n_rand, "val_acc": vm["accuracy"], "val_f1": vm["f1"], "test_acc": tm["accuracy"], "test_prec": tm["precision"], "test_rec": tm["recall"], "test_f1": tm["f1"]})

        # 3. FinnyGAN-CC sweep
        for n_s in SYNTH_SWEEP:
            se, sy, _ = fc.sample_class_conditional(cc_gens_cache[seed], tr_y, n_s, seed, device)
            vm, tm, _, _ = fc.train_eval_frozen_mlp(torch.cat([tr_emb, se], 0), torch.cat([tr_yt, sy], 0), va_emb, va_y, te_emb, te_y, seed=seed, device=device)
            t8_rows.append({"config": f"FinnyGAN-CC ({n_s})", "seed": seed, "n_synth": n_s, "val_acc": vm["accuracy"], "val_f1": vm["f1"], "test_acc": tm["accuracy"], "test_prec": tm["precision"], "test_rec": tm["recall"], "test_f1": tm["f1"]})

    t8_df = pd.DataFrame(t8_rows)
    t8_df.to_csv(os.path.join(DATA_DIR, "ablation_clean.csv"), index=False)
    t8_sum = t8_df.groupby(["config", "n_synth"])[["val_acc", "val_f1", "test_acc", "test_prec", "test_rec", "test_f1"]].agg(["mean", "std"])
    t8_sum.columns = [f"{a}_{b}" for a, b in t8_sum.columns]
    t8_sum = t8_sum.reset_index()
    t8_sum.to_csv(os.path.join(DATA_DIR, "ablation_clean_summary.csv"), index=False)
    print(t8_sum.to_string(index=False), flush=True)

    # Plot Table 8 chart
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    cfg_order = ["FinBERT-only", "FinBERT+RandomAug (1000)", "FinnyGAN-CC (1000)"]
    sub_a = t8_df[t8_df["config"].isin(cfg_order)].groupby("config")[["test_acc", "test_f1"]].agg(["mean", "std"])
    x = np.arange(len(cfg_order)); w = 0.32
    for i, (m, lbl, col) in enumerate([("test_acc", "Accuracy", "#4C72B0"), ("test_f1", "Weighted-F1", "#DD8452")]):
        ms = [sub_a.loc[c, (m, "mean")] for c in cfg_order]
        ss = [sub_a.loc[c, (m, "std")] for c in cfg_order]
        bs = ax1.bar(x + i * w, ms, w, yerr=ss, capsize=4, label=lbl, color=col, edgecolor="black", linewidth=0.6)
        for b, v in zip(bs, ms):
            ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.002, f"{v:.4f}", ha="center", va="bottom", fontsize=8)
    ax1.set_xticks(x + w / 2); ax1.set_xticklabels(["FinBERT-only", "RandomAug (1000)", "FinnyGAN (1000)"], fontsize=9)
    ax1.set_ylabel("Score"); ax1.set_title("(a) Ablation Config Comparison", fontweight="bold")
    ax1.set_ylim(0.79, 0.86); ax1.legend(fontsize=9); ax1.grid(axis="y", alpha=0.3)

    sw_order = [f"FinnyGAN-CC ({n})" for n in SYNTH_SWEEP]
    sub_b = t8_df[t8_df["config"].isin(sw_order)].groupby("n_synth")[["val_acc", "test_acc", "test_f1"]].agg(["mean", "std"])
    x2 = np.arange(len(SYNTH_SWEEP)); w2 = 0.25
    for i, (m, lbl, col) in enumerate([("val_acc", "Val Acc", "#2EC4B6"), ("test_acc", "Test Acc", "#4C72B0"), ("test_f1", "Test F1", "#DD8452")]):
        ms = [sub_b.loc[n, (m, "mean")] for n in SYNTH_SWEEP]
        ss = [sub_b.loc[n, (m, "std")] for n in SYNTH_SWEEP]
        ax2.bar(x2 + i * w2, ms, w2, yerr=ss, capsize=3, label=lbl, color=col, edgecolor="black", linewidth=0.5)
    ax2.set_xticks(x2 + w2); ax2.set_xticklabels([str(n) for n in SYNTH_SWEEP], fontsize=9)
    ax2.set_xlabel("# Synthetic Samples (Total Budget)"); ax2.set_ylabel("Score")
    ax2.set_title("(b) Synthetic Budget Sweep (Validation Peak at 1,000)", fontweight="bold")
    ax2.set_ylim(0.79, 0.86); ax2.legend(fontsize=8); ax2.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "ablation_chart_clean.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # 5. CLASS-CONDITIONAL VS RANDOM-LABEL + 10-SEED STATS (Tables 9 & 12)
    # =========================================================================
    print("\n--- [5/6] Running Tables 9 & 12: Random-Label vs Class-Conditional & 10-Seed Stats ---", flush=True)
    seed10_rows = []
    for seed in SEEDS_10:
        vm_b, tm_b, _, te_pred_b = fc.train_eval_frozen_mlp(tr_emb, tr_yt, va_emb, va_y, te_emb, te_y, seed=seed, device=device)
        se_rl, sy_rl = rl_synth_cache[seed]
        vm_r, tm_r, _, _ = fc.train_eval_frozen_mlp(torch.cat([tr_emb, se_rl], 0), torch.cat([tr_yt, sy_rl], 0), va_emb, va_y, te_emb, te_y, seed=seed, device=device)
        se_cc, sy_cc, _ = fc.sample_class_conditional(cc_gens_cache[seed], tr_y, N_OPT, seed, device)
        vm_c, tm_c, _, te_pred_c = fc.train_eval_frozen_mlp(torch.cat([tr_emb, se_cc], 0), torch.cat([tr_yt, sy_cc], 0), va_emb, va_y, te_emb, te_y, seed=seed, device=device)

        for cfg_lbl, vm, tm in [("FinBERT-only", vm_b, tm_b), ("FinnyGAN-RandomLabel", vm_r, tm_r), ("FinnyGAN-ClassConditional", vm_c, tm_c)]:
            seed10_rows.append({
                "config": cfg_lbl, "seed": seed, "n_synth": 0 if cfg_lbl == "FinBERT-only" else N_OPT,
                "val_acc": vm["accuracy"], "val_f1": vm["f1"],
                "test_acc": tm["accuracy"], "test_prec": tm["precision"], "test_rec": tm["recall"], "test_f1": tm["f1"],
            })

        # Save seed-42 predictions for error analysis below
        if seed == 42:
            seed42_preds_base = te_pred_b
            seed42_preds_cc = te_pred_c
            # Also extract softmax probabilities for seed 42 FinBERT-only vs FinnyGAN-CC
            fc.set_seed(42)
            gen42 = torch.Generator(); gen42.manual_seed(42)
            clf_c = fc.FrozenMLPClassifier().to(device)
            opt_c = torch.optim.AdamW(clf_c.parameters(), lr=fc.LR, weight_decay=0.01)
            crit = nn.CrossEntropyLoss()
            ldr_c = DataLoader(TensorDataset(torch.cat([tr_emb, se_cc], 0), torch.cat([tr_yt, sy_cc], 0)), batch_size=fc.BATCH_SIZE, shuffle=True, generator=gen42)
            clf_c.train()
            for _ in range(fc.EPOCHS):
                for xb, yb in ldr_c:
                    opt_c.zero_grad(); loss = crit(clf_c(xb.to(device)), yb.to(device)); loss.backward(); opt_c.step()
            clf_c.eval()
            with torch.no_grad():
                probs42_cc = F.softmax(clf_c(te_emb.to(device)), dim=-1).cpu().numpy()

    s10_df = pd.DataFrame(seed10_rows)
    s10_df.to_csv(os.path.join(DATA_DIR, "conditional_and_10seed_clean.csv"), index=False)

    # Summary for Table 9 (3 seeds: 42-44 and 10 seeds: 42-51)
    t9_3 = s10_df[s10_df["seed"].isin(SEEDS_3)].groupby("config")[["test_acc", "test_prec", "test_rec", "test_f1"]].agg(["mean", "std"])
    t9_3.columns = [f"{a}_{b}" for a, b in t9_3.columns]
    t9_3 = t9_3.reset_index()
    t9_3.to_csv(os.path.join(DATA_DIR, "conditional_clean_3seed_summary.csv"), index=False)

    t9_10 = s10_df.groupby("config")[["test_acc", "test_prec", "test_rec", "test_f1"]].agg(["mean", "std"])
    t9_10.columns = [f"{a}_{b}" for a, b in t9_10.columns]
    t9_10 = t9_10.reset_index()
    t9_10.to_csv(os.path.join(DATA_DIR, "conditional_clean_10seed_summary.csv"), index=False)
    print("Table 9 (3-seed 42-44):\n", t9_3.to_string(index=False), flush=True)
    print("Table 9 (10-seed 42-51):\n", t9_10.to_string(index=False), flush=True)

    save_bar_comparison(
        s10_df[s10_df["seed"].isin(SEEDS_3)], "config",
        ["FinBERT-only", "FinnyGAN-RandomLabel", "FinnyGAN-ClassConditional"],
        "Class-Conditional vs. Random-Label GAN (Clean Consolidated, N=1,000)",
        os.path.join(FIG_DIR, "conditional_gan_comparison_clean.png"),
    )

    # Table 12 Statistical Tests (CC vs Base, and CC vs RL)
    stat_rows = []
    piv_acc = s10_df.pivot(index="seed", columns="config", values="test_acc")
    piv_f1 = s10_df.pivot(index="seed", columns="config", values="test_f1")
    for comp_name, c_ref, c_target in [
        ("FinnyGAN-CC vs FinBERT-only", "FinBERT-only", "FinnyGAN-ClassConditional"),
        ("FinnyGAN-CC vs FinnyGAN-RandomLabel", "FinnyGAN-RandomLabel", "FinnyGAN-ClassConditional"),
        ("FinnyGAN-RandomLabel vs FinBERT-only", "FinBERT-only", "FinnyGAN-RandomLabel"),
    ]:
        for mname, piv in [("accuracy", piv_acc), ("f1", piv_f1)]:
            b = piv[c_ref].values
            a = piv[c_target].values
            diffs = a - b
            t_s, t_p = stats.ttest_rel(a, b)
            try:
                w_s, w_p = stats.wilcoxon(a, b)
            except ValueError:
                w_s, w_p = np.nan, np.nan
            ci_lo, ci_hi, ci_m = bootstrap_ci(diffs)
            stat_rows.append({
                "comparison": comp_name, "metric": mname,
                "mean_ref": float(np.mean(b)), "std_ref": float(np.std(b, ddof=1)),
                "mean_target": float(np.mean(a)), "std_target": float(np.std(a, ddof=1)),
                "mean_diff": float(np.mean(diffs)),
                "paired_t_stat": float(t_s), "paired_t_pval": float(t_p),
                "wilcoxon_stat": float(w_s), "wilcoxon_pval": float(w_p),
                "bootstrap_CI_lo": ci_lo, "bootstrap_CI_hi": ci_hi,
            })

    stat_df = pd.DataFrame(stat_rows)
    stat_df.to_csv(os.path.join(DATA_DIR, "statistical_significance_clean.csv"), index=False)
    print("\nTable 12 Statistical Significance (10 seeds, N=1,000):\n", stat_df.to_string(index=False), flush=True)

    # Boxplot for Table 12
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6))
    for ax, piv, ylabel, ttl in [
        (axes[0], piv_acc, "Test Accuracy", "Accuracy (10 Seeds, N=1,000)"),
        (axes[1], piv_f1, "Test Weighted-F1", "Weighted-F1 (10 Seeds, N=1,000)"),
    ]:
        data = [piv["FinBERT-only"].values, piv["FinnyGAN-RandomLabel"].values, piv["FinnyGAN-ClassConditional"].values]
        bp = ax.boxplot(data, labels=["FinBERT-only", "FinnyGAN-RL", "FinnyGAN-CC"], patch_artist=True, widths=0.48)
        for patch, col in zip(bp["boxes"], ["#4C72B0", "#55A868", "#DD8452"]):
            patch.set_facecolor(col); patch.set_alpha(0.75)
        for i, d in enumerate(data):
            jit = np.random.RandomState(0).normal(0, 0.025, len(d))
            ax.scatter(np.full(len(d), i + 1) + jit, d, c="black", s=22, zorder=5, alpha=0.65)
        ax.set_ylabel(ylabel); ax.set_title(ttl, fontweight="bold"); ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "significance_boxplot_clean.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # 6. ERROR ANALYSIS WITH FIXED {0: Neg, 1: Neu, 2: Pos} LABELS (Tables 10 & 11)
    # =========================================================================
    print("\n--- [6/6] Running Tables 10 & 11: Per-Class Error Analysis (Fixed Labels) ---", flush=True)
    prec_c, rec_c, f1_c, sup_c = precision_recall_fscore_support(te_y, seed42_preds_cc, labels=[0, 1, 2], zero_division=0)
    err_df = pd.DataFrame({
        "class_id": [0, 1, 2],
        "class_name": LABELS_ORDER,
        "precision": prec_c,
        "recall": rec_c,
        "f1": f1_c,
        "support": sup_c,
    })
    err_df.to_csv(os.path.join(DATA_DIR, "error_analysis_clean.csv"), index=False)
    print("Per-class error table (Seed 42, FinnyGAN-CC 1000, N=960):\n", err_df.to_string(index=False), flush=True)

    # Extract genuine test boundary cases for Table 11
    te_texts = te_df["text"].values
    helped_idx = [i for i in range(len(te_y)) if seed42_preds_base[i] != te_y[i] and seed42_preds_cc[i] == te_y[i]]
    both_wrong_idx = [i for i in range(len(te_y)) if seed42_preds_base[i] != te_y[i] and seed42_preds_cc[i] != te_y[i]]
    # Pick informative diverse classes among helped and highest-confidence mistakes among both_wrong
    qual_rows = []
    seen_cls = set()
    for i in helped_idx:
        if int(te_y[i]) not in seen_cls or len(qual_rows) < 3:
            seen_cls.add(int(te_y[i]))
            qual_rows.append({
                "idx": int(i), "text": str(te_texts[i]),
                "true_label": fc.LABEL_NAMES[int(te_y[i])],
                "pred_finbert": fc.LABEL_NAMES[int(seed42_preds_base[i])],
                "pred_finnygan": fc.LABEL_NAMES[int(seed42_preds_cc[i])],
                "finnygan_conf": float(probs42_cc[i, seed42_preds_cc[i]]),
                "outcome": "Helped",
            })
        if len(qual_rows) >= 3:
            break
    # Sort both_wrong by confidence descending
    both_wrong_idx.sort(key=lambda i: float(probs42_cc[i, seed42_preds_cc[i]]), reverse=True)
    for i in both_wrong_idx[:3]:
        qual_rows.append({
            "idx": int(i), "text": str(te_texts[i]),
            "true_label": fc.LABEL_NAMES[int(te_y[i])],
            "pred_finbert": fc.LABEL_NAMES[int(seed42_preds_base[i])],
            "pred_finnygan": fc.LABEL_NAMES[int(seed42_preds_cc[i])],
            "finnygan_conf": float(probs42_cc[i, seed42_preds_cc[i]]),
            "outcome": "Both Wrong",
        })
    qual_df = pd.DataFrame(qual_rows)
    qual_df.to_csv(os.path.join(DATA_DIR, "qualitative_examples_clean.csv"), index=False)
    print(f"\nGenuine Qualitative Cases extracted ({len(helped_idx)} helped total, {len(both_wrong_idx)} both-wrong total):", flush=True)
    for _, r in qual_df.iterrows():
        print(f"  [{r['outcome']}] True={r['true_label']} | Base={r['pred_finbert']} | GAN={r['pred_finnygan']} ({r['finnygan_conf']:.3f}) | {r['text'][:95]}", flush=True)

    # Error analysis 2-panel figure
    cm = confusion_matrix(te_y, seed42_preds_cc, labels=[0, 1, 2])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))
    im = ax1.imshow(cm, cmap="Blues", interpolation="nearest")
    ax1.figure.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
    ax1.set(xticks=[0, 1, 2], yticks=[0, 1, 2], xticklabels=LABELS_ORDER, yticklabels=LABELS_ORDER,
            ylabel="True Label", xlabel="Predicted Label", title="(a) FinnyGAN Confusion Matrix (N=960)")
    th = cm.max() / 2.0
    for i in range(3):
        for j in range(3):
            ax1.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > th else "black", fontweight="bold")

    x3 = np.arange(3); w3 = 0.25
    for i, (m, col) in enumerate([("precision", "#4C72B0"), ("recall", "#55A868"), ("f1", "#DD8452")]):
        bs = ax2.bar(x3 + i * w3, err_df[m].values, w3, label=m.capitalize(), color=col, edgecolor="black", linewidth=0.5)
        for b, v in zip(bs, err_df[m].values):
            ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    ax2.set_xticks(x3 + w3); ax2.set_xticklabels(LABELS_ORDER)
    ax2.set_ylabel("Score"); ax2.set_ylim(0, 1.08); ax2.set_title("(b) Per-Class Metrics (Clean Labels)", fontweight="bold")
    ax2.legend(fontsize=9); ax2.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "error_analysis_clean.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"\nALL STAGE 2 EXPERIMENTS COMPLETE in {time.time() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
