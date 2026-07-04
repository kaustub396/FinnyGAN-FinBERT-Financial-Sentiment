"""
Error Analysis: Per-class metrics + worst misclassifications
=============================================================
Loads the saved FinnyGAN model from finbert_fiqa_final/, runs inference
on the FiQA test set, and produces:
  1. Per-class precision / recall / F1 breakdown
  2. Top-10 worst misclassifications (lowest confidence in correct class)
  3. Confusion-matrix heatmap + per-class bar chart

Outputs:
  - data/error_analysis.csv          (per-class + misclassifications)
  - figures/error_analysis.png        (composite figure)
"""

import os, sys, random, warnings
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from transformers import BertTokenizer, BertForSequenceClassification
from sklearn.metrics import (
    classification_report, confusion_matrix,
    precision_recall_fscore_support, accuracy_score,
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

# ──────────────────────────── paths ────────────────────────────
TEST_CSV    = r"E:\Research-8177\fiqa_test.csv"
MODEL_DIR   = r"E:\Research-8177\finbert_fiqa_final"
OUT_DATA    = r"E:\Research-8177\FinnyGAN_Review1\data"
OUT_FIG     = r"E:\Research-8177\FinnyGAN_Review1\figures"
os.makedirs(OUT_DATA, exist_ok=True)
os.makedirs(OUT_FIG, exist_ok=True)

LABEL_MAP   = {0: "Neutral", 1: "Positive", 2: "Negative"}
NUM_LABELS  = 3
BATCH_SIZE  = 16
SEED        = 42
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")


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


def run_inference(model, test_ids, test_masks, batch_size=BATCH_SIZE):
    """Return predictions, probabilities, and true-class confidences."""
    model.eval()
    dataset = TensorDataset(test_ids, test_masks)
    loader  = DataLoader(dataset, batch_size=batch_size)

    all_logits = []
    with torch.no_grad():
        for b_ids, b_masks in loader:
            logits = model(b_ids.to(DEVICE), attention_mask=b_masks.to(DEVICE)).logits
            all_logits.append(logits.cpu())

    all_logits = torch.cat(all_logits, dim=0)
    probs = F.softmax(all_logits, dim=-1)
    preds = probs.argmax(dim=-1)
    return preds.numpy(), probs.numpy()


def find_worst_misclassifications(texts, true_labels, preds, probs, n=10):
    """Identify the n samples with the lowest confidence in the TRUE class."""
    records = []
    for i in range(len(texts)):
        if preds[i] != true_labels[i]:
            conf_true  = probs[i, true_labels[i]]
            conf_pred  = probs[i, preds[i]]
            records.append({
                "idx": i,
                "text": texts[i],
                "true_label": LABEL_MAP[true_labels[i]],
                "pred_label": LABEL_MAP[preds[i]],
                "conf_true_class": float(conf_true),
                "conf_pred_class": float(conf_pred),
            })

    # Sort by confidence in the predicted (wrong) class -- highest = most
    # confident mistake
    records.sort(key=lambda r: r["conf_pred_class"], reverse=True)
    return records[:n]


def plot_error_analysis(true_labels, preds, per_class_df, worst_df):
    """Composite figure: confusion matrix + per-class metrics."""
    fig, axes = plt.subplots(1, 3, figsize=(20, 5.5))
    class_names = [LABEL_MAP[i] for i in range(NUM_LABELS)]

    # ── Panel 1: Confusion matrix ──
    cm = confusion_matrix(true_labels, preds)
    ax = axes[0]
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(xticks=np.arange(cm.shape[1]),
           yticks=np.arange(cm.shape[0]),
           xticklabels=class_names, yticklabels=class_names,
           ylabel='True label',
           xlabel='Predicted label')
    
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], 'd'),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    ax.set_title("(a) Confusion Matrix", fontsize=12, fontweight="bold")

    # ── Panel 2: Per-class P / R / F1 bars ──
    ax2 = axes[1]
    x = np.arange(NUM_LABELS)
    w = 0.25
    metrics = ["precision", "recall", "f1"]
    colors  = ["#4C72B0", "#55A868", "#DD8452"]
    for i, (m, c) in enumerate(zip(metrics, colors)):
        vals = per_class_df[m].values
        bars = ax2.bar(x + i * w, vals, w, label=m.capitalize(), color=c,
                       edgecolor="black", linewidth=0.5)
        for bar, v in zip(bars, vals):
            ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                     f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    ax2.set_xticks(x + w)
    ax2.set_xticklabels(class_names, fontsize=10)
    ax2.set_ylabel("Score", fontsize=11)
    ax2.set_title("(b) Per-class Metrics", fontsize=12, fontweight="bold")
    ax2.set_ylim(0, 1.1)
    ax2.legend(fontsize=9)
    ax2.grid(axis="y", alpha=0.3)

    # ── Panel 3: Worst misclassifications confidence ──
    ax3 = axes[2]
    if len(worst_df) > 0:
        y_pos = np.arange(len(worst_df))
        short_texts = [t[:50] + "..." if len(t) > 50 else t for t in worst_df["text"]]
        ax3.barh(y_pos, worst_df["conf_pred_class"], color="#C44E52",
                 edgecolor="black", linewidth=0.5, alpha=0.8)
        ax3.set_yticks(y_pos)
        ax3.set_yticklabels(
            [f"{worst_df.iloc[i]['true_label']}->" 
             f"{worst_df.iloc[i]['pred_label']}"
             for i in range(len(worst_df))],
            fontsize=7,
        )
        ax3.set_xlabel("Confidence in wrong class", fontsize=10)
        ax3.set_title("(c) Top-10 Worst Misclassifications", fontsize=12,
                       fontweight="bold")
        ax3.invert_yaxis()
    else:
        ax3.text(0.5, 0.5, "No misclassifications!", ha="center", va="center",
                 fontsize=14, transform=ax3.transAxes)
        ax3.set_title("(c) Top-10 Worst Misclassifications", fontsize=12,
                       fontweight="bold")

    plt.tight_layout()
    fig_path = os.path.join(OUT_FIG, "error_analysis.png")
    fig.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure saved -> {fig_path}")


# ──────────────────────────── main ─────────────────────────────
def main():
    set_seed(SEED)
    print(f"Device: {DEVICE}")

    # Load test data
    test_df   = pd.read_csv(TEST_CSV)
    texts     = test_df["text"].values
    labels    = test_df["label"].values

    # Load saved model
    print(f"Loading model from {MODEL_DIR} ...")
    tokenizer = BertTokenizer.from_pretrained(MODEL_DIR)
    model     = BertForSequenceClassification.from_pretrained(
        MODEL_DIR, num_labels=NUM_LABELS
    ).to(DEVICE)

    te_ids, te_masks = tokenize(texts, tokenizer)

    # Run inference
    print("Running inference ...")
    preds, probs = run_inference(model, te_ids, te_masks)

    # ── Per-class metrics ──
    prec, rec, f1, support = precision_recall_fscore_support(
        labels, preds, average=None, labels=[0, 1, 2], zero_division=0
    )
    per_class = pd.DataFrame({
        "class_id": [0, 1, 2],
        "class_name": [LABEL_MAP[i] for i in range(NUM_LABELS)],
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "support": support.astype(int),
    })

    overall_acc = accuracy_score(labels, preds)
    overall_f1  = np.average(f1, weights=support)

    print("\nPer-class metrics:")
    print(per_class.to_string(index=False))
    print(f"\nOverall accuracy: {overall_acc:.4f}")
    print(f"Weighted F1:      {overall_f1:.4f}")

    # ── Worst misclassifications ──
    worst = find_worst_misclassifications(texts, labels, preds, probs, n=10)
    worst_df = pd.DataFrame(worst)
    if len(worst_df) > 0:
        # Add numeric label IDs for plotting
        inv_map = {v: k for k, v in LABEL_MAP.items()}
        worst_df["true_label_id"] = worst_df["true_label"].map(inv_map)
        worst_df["pred_label_id"] = worst_df["pred_label"].map(inv_map)

    print(f"\nTop-10 worst misclassifications:")
    for i, r in enumerate(worst):
        print(f"  {i+1}. [{r['true_label']}->{r['pred_label']}] "
              f"conf={r['conf_pred_class']:.4f}  \"{r['text'][:80]}...\"")

    # ── Save CSV ──
    csv_path = os.path.join(OUT_DATA, "error_analysis.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        f.write("# === Per-class metrics ===\n")
        per_class.to_csv(f, index=False)
        f.write(f"\n# Overall accuracy: {overall_acc:.4f}\n")
        f.write(f"# Weighted F1: {overall_f1:.4f}\n")
        f.write("\n# === Top-10 worst misclassifications ===\n")
        if len(worst_df) > 0:
            worst_df.to_csv(f, index=False)
    print(f"Results saved -> {csv_path}")

    # ── Plot ──
    plot_error_analysis(labels, preds, per_class, worst_df)

    del model
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
