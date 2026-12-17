"""
FinnyGAN Matched Transformer Benchmarks & Cross-Dataset Evaluation
=================================================================
Runs 100%-matched comparisons across BOTH clean, zero-overlap datasets using identical
splits, seeds, batch size (16), epochs (3), max_len (128), optimizer (AdamW lr=2e-5),
and aligned label space {0: Negative, 1: Neutral, 2: Positive}:

  1. Financial PhraseBank (3,391 train / 485 val / 970 test), Seeds 42-44 E2E:
     - RoBERTa-base, FinRoBERTa (DAPT via FINROBERTA_PATH), FinBERT-only (aligned),
       FinBERT+RandomAug (1000, isolated RNG), FinnyGAN-CC (1000, two-stage E2E)
  2. Financial PhraseBank Algorithm 1 Frozen MLP across 10 seeds (42-51) at lr=2e-5 & 1e-4:
     - FinBERT-only, RandomAug (1000), FinnyGAN-CC (1000)
  3. Clean Consolidated Corpus (3,362 train / 483 val / 960 test), Seeds 42-44 E2E:
     - RoBERTa-base, FinRoBERTa, FinBERT-only (aligned), FinnyGAN-CC (1000, two-stage E2E)

Saves verified CSVs & 300 DPI confusion matrix PNGs in data/ and figures/.
"""

import os
import sys
import time
import numpy as np
import pandas as pd
import torch
from scipy import stats
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
import finnygan_core as fc

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(BASE_DIR, "data")
FIG_DIR = os.path.join(BASE_DIR, "figures")
FINROBERTA_DIR = os.environ.get("FINROBERTA_PATH", "finroberta-dapt")
SEEDS_3 = [42, 43, 44]
SEEDS_10 = list(range(42, 52))
N_SYNTH = 1000
LABELS_ORDER = ["Negative", "Neutral", "Positive"]


def save_cm_png(cm: np.ndarray, title: str, png_path: str, csv_path: str):
    """Save raw confusion matrix CSV and clean 300 DPI plot."""
    np.savetxt(csv_path, cm, delimiter=",", fmt="%d")
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set(
        xticks=np.arange(3),
        yticks=np.arange(3),
        xticklabels=LABELS_ORDER,
        yticklabels=LABELS_ORDER,
        xlabel="Predicted Label",
        ylabel="True Label",
        title=title,
    )
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, f"{cm[i, j]}",
                ha="center", va="center", fontsize=10,
                color="white" if cm[i, j] > thresh else "black",
            )
    plt.tight_layout()
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_roberta_family_e2e(
    model_path: str,
    tr_texts, tr_y: np.ndarray,
    va_texts, va_y: np.ndarray,
    te_texts, te_y: np.ndarray,
    seed: int,
    device,
    lr: float = fc.LR,
    epochs: int = fc.EPOCHS,
    batch_size: int = fc.BATCH_SIZE,
):
    """Fine-tune RoBERTa / FinRoBERTa under identical plain AdamW loop as FinBERT."""
    fc.set_seed(seed)
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=fc._LOCAL_ONLY)
    tr_ids, tr_masks = fc.tokenize_texts(tr_texts, tok)
    va_ids, va_masks = fc.tokenize_texts(va_texts, tok)
    te_ids, te_masks = fc.tokenize_texts(te_texts, tok)

    model = AutoModelForSequenceClassification.from_pretrained(
        model_path, num_labels=fc.NUM_LABELS, local_files_only=fc._LOCAL_ONLY
    )
    model.config.id2label = dict(fc.LABEL_NAMES)
    model.config.label2id = dict(fc.NAME_TO_ID)
    model.to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    gen = torch.Generator()
    gen.manual_seed(seed)
    loader = DataLoader(
        TensorDataset(tr_ids, tr_masks, torch.tensor(tr_y, dtype=torch.long)),
        batch_size=batch_size, shuffle=True, generator=gen,
    )
    for _ in range(epochs):
        model.train()
        for b_ids, b_masks, b_y in loader:
            b_ids, b_masks, b_y = b_ids.to(device), b_masks.to(device), b_y.to(device)
            opt.zero_grad()
            loss = model(b_ids, attention_mask=b_masks, labels=b_y).loss
            loss.backward()
            opt.step()

    def _eval(ids, masks, y_true):
        model.eval()
        ev_loader = DataLoader(TensorDataset(ids, masks), batch_size=batch_size, shuffle=False)
        preds = []
        with torch.no_grad():
            for b_ids, b_masks in ev_loader:
                logits = model(b_ids.to(device), attention_mask=b_masks.to(device)).logits
                preds.extend(logits.argmax(dim=-1).cpu().tolist())
        return fc.compute_metrics(y_true, preds), np.array(preds, dtype=int)

    vm, _ = _eval(va_ids, va_masks, va_y)
    tm, tpreds = _eval(te_ids, te_masks, te_y)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return vm, tm, tpreds


def summarize(df: pd.DataFrame, group_cols):
    s = df.groupby(group_cols)[["val_acc", "val_f1", "test_acc", "test_prec", "test_rec", "test_f1"]].agg(["mean", "std"])
    s.columns = [f"{a}_{b}" for a, b in s.columns]
    return s.reset_index()


def evaluate_e2e_dataset(
    ds_key: str,
    prefix: str,
    include_random_aug: bool,
    device,
    t_global0: float,
):
    """Run matched 3-seed E2E comparison and save Seed-42 confusion matrices."""
    tr_df = pd.read_csv(os.path.join(DATA_DIR, f"{prefix}_train.csv"))
    va_df = pd.read_csv(os.path.join(DATA_DIR, f"{prefix}_val.csv"))
    te_df = pd.read_csv(os.path.join(DATA_DIR, f"{prefix}_test.csv"))

    tr_txt, tr_y = tr_df["text"].astype(str).values, tr_df["label"].values.astype(int)
    va_txt, va_y = va_df["text"].astype(str).values, va_df["label"].values.astype(int)
    te_txt, te_y = te_df["text"].astype(str).values, te_df["label"].values.astype(int)

    tok = fc.load_tokenizer()
    tr_ids, tr_masks = fc.tokenize_texts(tr_txt, tok)
    va_ids, va_masks = fc.tokenize_texts(va_txt, tok)
    te_ids, te_masks = fc.tokenize_texts(te_txt, tok)
    tr_yt = torch.tensor(tr_y, dtype=torch.long)
    va_yt = torch.tensor(va_y, dtype=torch.long)
    te_yt = torch.tensor(te_y, dtype=torch.long)

    fc.set_seed(42)
    tr_emb = fc.extract_cls_embeddings(tr_txt, tok, device)
    emb_mean, emb_std = tr_emb.mean(dim=0, keepdim=True), tr_emb.std(dim=0, keepdim=True) + 1e-6

    rows = []
    cm_saved = {}
    for seed in SEEDS_3:
        t_s = time.perf_counter()
        # 1. RoBERTa-base & FinRoBERTa (DAPT)
        for m_lbl, m_path in [("RoBERTa-base", "roberta-base"), ("FinRoBERTa", FINROBERTA_DIR)]:
            t0 = time.perf_counter()
            vm, tm, _ = run_roberta_family_e2e(m_path, tr_txt, tr_y, va_txt, va_y, te_txt, te_y, seed, device)
            rows.append({
                "dataset": ds_key, "model": m_lbl, "seed": seed,
                "val_acc": vm["accuracy"], "val_f1": vm["f1"],
                "test_acc": tm["accuracy"], "test_prec": tm["precision"],
                "test_rec": tm["recall"], "test_f1": tm["f1"],
            })
            if seed == 42:
                cm_saved[m_lbl] = tm["confusion_matrix"]
            print(f"[{ds_key}][seed={seed}] {m_lbl:24s}: acc={tm['accuracy']:.4f}, f1={tm['f1']:.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)

        # 2. Train Stage-1 CC-GANs & matched random noise for this seed
        gens = fc.train_class_conditional_generators(tr_emb, tr_y, seed, device)
        se, sy, _ = fc.sample_class_conditional(gens, tr_y, N_SYNTH, seed, device)
        fc.set_seed(seed)
        re_emb = emb_mean + torch.randn(N_SYNTH, fc.EMBED_DIM) * emb_std
        re_lbl = torch.randint(0, fc.NUM_LABELS, (N_SYNTH,), dtype=torch.long)

        fb_configs = [("FinBERT-only (aligned)", None, None)]
        if include_random_aug:
            fb_configs.append(("FinBERT+RandomAug (1000)", re_emb, re_lbl))
        fb_configs.append(("FinnyGAN-CC (1000, E2E)", se, sy))

        for m_lbl, ee, ey in fb_configs:
            t0 = time.perf_counter()
            vm, tm, _, _ = fc.finetune_e2e_with_fixed_latent(
                tr_ids, tr_masks, tr_yt, va_ids, va_masks, va_yt, te_ids, te_masks, te_yt,
                seed=seed, device=device, extra_embeddings=ee, extra_labels=ey, align_head=True,
            )
            rows.append({
                "dataset": ds_key, "model": m_lbl, "seed": seed,
                "val_acc": vm["accuracy"], "val_f1": vm["f1"],
                "test_acc": tm["accuracy"], "test_prec": tm["precision"],
                "test_rec": tm["recall"], "test_f1": tm["f1"],
            })
            if seed == 42 or m_lbl == "FinBERT-only (aligned)":
                cm_saved[f"{m_lbl}_s{seed}"] = tm["confusion_matrix"]
            print(f"[{ds_key}][seed={seed}] {m_lbl:24s}: acc={tm['accuracy']:.4f}, f1={tm['f1']:.4f} ({time.perf_counter()-t0:.1f}s | total {time.time()-t_global0:.0f}s)", flush=True)

    # Save Seed-42 confusion matrices cleanly
    for key, fname, title in [
        ("RoBERTa-base", f"{prefix}_roberta_seed42_cm", f"{ds_key}: RoBERTa-base (Seed 42)"),
        ("FinRoBERTa", f"{prefix}_finroberta_seed42_cm", f"{ds_key}: FinRoBERTa (Seed 42)"),
        ("FinBERT-only (aligned)_s42", f"{prefix}_finbert_seed42_cm", f"{ds_key}: FinBERT-only (Seed 42)"),
        ("FinnyGAN-CC (1000, E2E)_s42", f"{prefix}_finnygan_e2e_seed42_cm", f"{ds_key}: FinnyGAN-CC E2E (Seed 42)"),
    ]:
        if key in cm_saved:
            save_cm_png(
                cm_saved[key], title,
                os.path.join(FIG_DIR, f"{fname}.png"),
                os.path.join(DATA_DIR, f"{fname}.csv"),
            )

    df = pd.DataFrame(rows)
    sdf = summarize(df, ["dataset", "model"])
    df.to_csv(os.path.join(DATA_DIR, f"table5_{prefix}_e2e_clean.csv"), index=False)
    sdf.to_csv(os.path.join(DATA_DIR, f"table5_{prefix}_e2e_summary.csv"), index=False)
    print(f"\n=== {ds_key} E2E Summary (Seeds 42-44) ===", flush=True)
    print(sdf.to_string(index=False), flush=True)
    return tr_emb, tr_y, tr_yt, va_txt, va_y, te_txt, te_y


def run_phrasebank_frozen_10seed(tr_emb, tr_y, tr_yt, va_txt, va_y, te_txt, te_y, device):
    """Run Algorithm 1 Frozen MLP across 10 seeds (42-51) on Financial PhraseBank."""
    print("\n--- Running Financial PhraseBank Algorithm 1 Frozen (Seeds 42-51) ---", flush=True)
    tok = fc.load_tokenizer()
    va_emb = fc.extract_cls_embeddings(va_txt, tok, device)
    te_emb = fc.extract_cls_embeddings(te_txt, tok, device)
    emb_mean, emb_std = tr_emb.mean(dim=0, keepdim=True), tr_emb.std(dim=0, keepdim=True) + 1e-6

    rows = []
    for seed in SEEDS_10:
        gens = fc.train_class_conditional_generators(tr_emb, tr_y, seed, device)
        se, sy, _ = fc.sample_class_conditional(gens, tr_y, N_SYNTH, seed, device)
        fc.set_seed(seed)
        re_emb = emb_mean + torch.randn(N_SYNTH, fc.EMBED_DIM) * emb_std
        re_lbl = torch.randint(0, fc.NUM_LABELS, (N_SYNTH,), dtype=torch.long)

        for lr, ep in [(2e-5, 3), (1e-4, 15)]:
            for cfg, xe, xy in [
                ("FinBERT-only", tr_emb, tr_yt),
                ("FinBERT+RandomAug (1000)", torch.cat([tr_emb, re_emb], 0), torch.cat([tr_yt, re_lbl], 0)),
                ("FinnyGAN-CC (1000)", torch.cat([tr_emb, se], 0), torch.cat([tr_yt, sy], 0)),
            ]:
                vm, tm, _, _ = fc.train_eval_frozen_mlp(xe, xy, va_emb, va_y, te_emb, te_y, seed=seed, device=device, epochs=ep, lr=lr)
                rows.append({
                    "lr": lr, "epochs": ep, "config": cfg, "seed": seed,
                    "val_acc": vm["accuracy"], "val_f1": vm["f1"],
                    "test_acc": tm["accuracy"], "test_prec": tm["precision"],
                    "test_rec": tm["recall"], "test_f1": tm["f1"],
                })

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(DATA_DIR, "table5_phrasebank_frozen10_clean.csv"), index=False)
    sdf = summarize(df, ["lr", "epochs", "config"])
    sdf.to_csv(os.path.join(DATA_DIR, "table5_phrasebank_frozen10_summary.csv"), index=False)
    print(sdf.to_string(index=False), flush=True)


def main():
    t0 = time.time()
    device = fc.get_device()
    print(f"Matched Benchmark Device: {device}", flush=True)

    pb_tr_emb, pb_tr_y, pb_tr_yt, pb_va_txt, pb_va_y, pb_te_txt, pb_te_y = evaluate_e2e_dataset(
        "PhraseBank", "phrasebank", include_random_aug=True, device=device, t_global0=t0
    )
    run_phrasebank_frozen_10seed(pb_tr_emb, pb_tr_y, pb_tr_yt, pb_va_txt, pb_va_y, pb_te_txt, pb_te_y, device)

    evaluate_e2e_dataset(
        "Consolidated", "consolidated", include_random_aug=False, device=device, t_global0=t0
    )

    print(f"\nMatched Benchmark Suite COMPLETE in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
