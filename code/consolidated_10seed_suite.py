"""
FinnyGAN 10-Seed Benchmarks (Tables 6 & 8, Seeds 42-51)
=======================================================
Extends Table 6 (Augmentation Baselines: FinBERT-only, SMOTE, Mixup, VAE, FinnyGAN-CC)
and Table 8 (Ablation Sweep: RandomAug 250/1000, FinnyGAN-CC 250/500/1000/2000) across
ALL 10 deterministic seeds (42-51) on the Clean Consolidated Corpus (3,362 / 483 / 960),
guaranteeing exact bit-for-bit consistency with Tables 9 & 12 under Algorithm 1.
"""

import os
import sys
import time
import numpy as np
import pandas as pd
import torch
from scipy import stats

sys.path.insert(0, os.path.dirname(__file__))
import finnygan_core as fc
from consolidated_experiments import (
    DATA_DIR, FIG_DIR, SEEDS_10, SYNTH_SWEEP, N_OPT,
    smote_augment, mixup_augment, vae_augment,
    bootstrap_ci, save_bar_comparison,
)


def main():
    t0 = time.time()
    device = fc.get_device()
    print(f"FinnyGAN 10-Seed Tables 6 & 8 Device: {device}", flush=True)

    tr_df = pd.read_csv(os.path.join(DATA_DIR, "consolidated_train.csv"))
    va_df = pd.read_csv(os.path.join(DATA_DIR, "consolidated_val.csv"))
    te_df = pd.read_csv(os.path.join(DATA_DIR, "consolidated_test.csv"))

    tok = fc.load_tokenizer()
    fc.set_seed(42)
    tr_emb = fc.extract_cls_embeddings(tr_df["text"].values, tok, device)
    va_emb = fc.extract_cls_embeddings(va_df["text"].values, tok, device)
    te_emb = fc.extract_cls_embeddings(te_df["text"].values, tok, device)
    tr_np = tr_emb.numpy()
    tr_y = tr_df["label"].values.astype(int)
    va_y = va_df["label"].values.astype(int)
    te_y = te_df["label"].values.astype(int)
    tr_yt = torch.tensor(tr_y, dtype=torch.long)

    print("Training 10-seed CC-GANs (Seeds 42..51)...", flush=True)
    cc_gens = {s: fc.train_class_conditional_generators(tr_emb, tr_y, s, device) for s in SEEDS_10}

    # --- Table 6: 10-Seed Augmentation Baselines (N=1,000) ---
    print("\n--- Running 10-Seed Table 6: Augmentation Baselines (Seeds 42-51, N=1000) ---", flush=True)
    t6_rows = []
    for method in ["FinBERT-only", "SMOTE", "Mixup", "VAE", "FinnyGAN-CC"]:
        for seed in SEEDS_10:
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
                se, sy, _ = fc.sample_class_conditional(cc_gens[seed], tr_y, N_OPT, seed, device)
                xe, xy = torch.cat([tr_emb, se], 0), torch.cat([tr_yt, sy], 0)

            vm, tm, _, _ = fc.train_eval_frozen_mlp(xe, xy, va_emb, va_y, te_emb, te_y, seed=seed, device=device)
            t6_rows.append({
                "method": method, "seed": seed, "n_synth": 0 if method == "FinBERT-only" else N_OPT,
                "val_acc": vm["accuracy"], "val_f1": vm["f1"],
                "test_acc": tm["accuracy"], "test_prec": tm["precision"], "test_rec": tm["recall"], "test_f1": tm["f1"],
            })

    t6_df = pd.DataFrame(t6_rows)
    t6_df.to_csv(os.path.join(DATA_DIR, "augmentation_baselines_10seed_clean.csv"), index=False)
    t6_sum = t6_df.groupby("method")[["val_acc", "val_f1", "test_acc", "test_prec", "test_rec", "test_f1"]].agg(["mean", "std"])
    t6_sum.columns = [f"{a}_{b}" for a, b in t6_sum.columns]
    t6_sum = t6_sum.reset_index()
    t6_sum.to_csv(os.path.join(DATA_DIR, "augmentation_baselines_10seed_clean_summary.csv"), index=False)
    print(t6_sum.to_string(index=False), flush=True)

    save_bar_comparison(
        t6_df, "method", ["FinBERT-only", "SMOTE", "Mixup", "VAE", "FinnyGAN-CC"],
        "Augmentation Baselines on Clean Consolidated Corpus (10 Seeds: 42-51, N=1,000)",
        os.path.join(FIG_DIR, "augmentation_baselines_10seed_clean.png"),
    )

    # Paired significance comparisons vs FinnyGAN-CC across 10 seeds
    print("\n--- 10-Seed Table 6 Paired Statistics (FinnyGAN-CC vs each method) ---", flush=True)
    stat_rows = []
    piv_acc = t6_df.pivot(index="seed", columns="method", values="test_acc")
    piv_f1 = t6_df.pivot(index="seed", columns="method", values="test_f1")
    for ref in ["FinBERT-only", "VAE", "Mixup", "SMOTE"]:
        for m_lbl, piv in [("accuracy", piv_acc), ("f1", piv_f1)]:
            a = piv["FinnyGAN-CC"].values
            b = piv[ref].values
            diffs = a - b
            t_stat, t_pval = stats.ttest_rel(a, b)
            try:
                w_stat, w_pval = stats.wilcoxon(a, b)
            except Exception:
                w_stat, w_pval = 0.0, 1.0
            ci_lo, ci_hi, _ = bootstrap_ci(diffs)
            stat_rows.append({
                "comparison": f"FinnyGAN-CC vs {ref}", "metric": m_lbl,
                "mean_ref": float(np.mean(b)), "std_ref": float(np.std(b, ddof=1)),
                "mean_target": float(np.mean(a)), "std_target": float(np.std(a, ddof=1)),
                "mean_diff": float(np.mean(diffs)),
                "paired_t_stat": float(t_stat), "paired_t_pval": float(t_pval),
                "wilcoxon_stat": float(w_stat), "wilcoxon_pval": float(w_pval),
                "bootstrap_CI_lo": ci_lo, "bootstrap_CI_hi": ci_hi,
            })
            print(f"  FinnyGAN-CC vs {ref:12s} ({m_lbl:8s}): diff={np.mean(diffs):+.4f} | t={t_stat:.3f} (p={t_pval:.4f}), W={w_stat:.1f} (p={w_pval:.4f}), CI=[{ci_lo:+.4f}, {ci_hi:+.4f}]", flush=True)
    pd.DataFrame(stat_rows).to_csv(os.path.join(DATA_DIR, "augmentation_baselines_10seed_stats.csv"), index=False)

    # --- Table 8: 10-Seed Ablation Sweep (Seeds 42-51) ---
    print("\n--- Running 10-Seed Table 8: Ablation & Sample-Count Sweep (Seeds 42-51) ---", flush=True)
    t8_rows = []
    for seed in SEEDS_10:
        vm, tm, _, _ = fc.train_eval_frozen_mlp(tr_emb, tr_yt, va_emb, va_y, te_emb, te_y, seed=seed, device=device)
        t8_rows.append({"config": "FinBERT-only", "seed": seed, "n_synth": 0, "val_acc": vm["accuracy"], "val_f1": vm["f1"], "test_acc": tm["accuracy"], "test_prec": tm["precision"], "test_rec": tm["recall"], "test_f1": tm["f1"]})

        for n_rand in [250, 1000]:
            fc.set_seed(seed)
            re_emb = torch.randn(n_rand, fc.EMBED_DIM)
            re_lbl = torch.randint(0, fc.NUM_LABELS, (n_rand,), dtype=torch.long)
            vm, tm, _, _ = fc.train_eval_frozen_mlp(torch.cat([tr_emb, re_emb], 0), torch.cat([tr_yt, re_lbl], 0), va_emb, va_y, te_emb, te_y, seed=seed, device=device)
            t8_rows.append({"config": f"FinBERT+RandomAug ({n_rand})", "seed": seed, "n_synth": n_rand, "val_acc": vm["accuracy"], "val_f1": vm["f1"], "test_acc": tm["accuracy"], "test_prec": tm["precision"], "test_rec": tm["recall"], "test_f1": tm["f1"]})

        for n_s in SYNTH_SWEEP:
            se, sy, _ = fc.sample_class_conditional(cc_gens[seed], tr_y, n_s, seed, device)
            vm, tm, _, _ = fc.train_eval_frozen_mlp(torch.cat([tr_emb, se], 0), torch.cat([tr_yt, sy], 0), va_emb, va_y, te_emb, te_y, seed=seed, device=device)
            t8_rows.append({"config": f"FinnyGAN-CC ({n_s})", "seed": seed, "n_synth": n_s, "val_acc": vm["accuracy"], "val_f1": vm["f1"], "test_acc": tm["accuracy"], "test_prec": tm["precision"], "test_rec": tm["recall"], "test_f1": tm["f1"]})

    t8_df = pd.DataFrame(t8_rows)
    t8_df.to_csv(os.path.join(DATA_DIR, "ablation_10seed_clean.csv"), index=False)
    t8_sum = t8_df.groupby(["config", "n_synth"])[["val_acc", "val_f1", "test_acc", "test_prec", "test_rec", "test_f1"]].agg(["mean", "std"])
    t8_sum.columns = [f"{a}_{b}" for a, b in t8_sum.columns]
    t8_sum = t8_sum.reset_index()
    t8_sum.to_csv(os.path.join(DATA_DIR, "ablation_10seed_clean_summary.csv"), index=False)
    print(t8_sum.to_string(index=False), flush=True)

    print(f"\n10-seed Tables 6 & 8 suite COMPLETE in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
