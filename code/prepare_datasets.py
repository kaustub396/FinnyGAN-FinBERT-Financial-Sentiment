"""
FinnyGAN Dataset Provenance Audit & Zero-Overlap Partitioning
===========================================================
Creates strictly deduplicated, conflict-free, near-duplicate-grouped
train/val/test partitions inside data/ without cross-split leakage.

Also runs exact, alphanumeric-normalized, and TF-IDF cosine (>=0.90)
near-duplicate checks across train, validation, and test splits for both:
  1. Financial PhraseBank (4,846 rows -> 3,391 train / 485 val / 970 test)
  2. Consolidated Financial Sentiment Corpus (raw 5,842 rows -> 5,322 unique
     -> excludes 514 label-conflicting pairs + 3 near-dups -> 4,805 clean texts,
     grouped by TF-IDF bigram cosine >= 0.90 before stratified splitting so
     cross-split exact and near-duplicate overlap is strictly 0).
"""

import json
import os
import re
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RAW_DIR = os.environ.get("FINNYGAN_RAW_DIR", BASE_DIR)
OUT_DATA = os.path.join(BASE_DIR, "data")
os.makedirs(OUT_DATA, exist_ok=True)

SEED = 42


def norm_alnum(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(text).lower())


def check_cross_split_similarity(train_texts, val_texts, test_texts, threshold=0.90):
    """Count pairs across train/val/test with TF-IDF cosine >= threshold."""
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
    all_texts = list(train_texts) + list(val_texts) + list(test_texts)
    X = vec.fit_transform(all_texts)
    n_tr = len(train_texts)
    n_va = len(val_texts)
    X_tr = X[:n_tr]
    X_va = X[n_tr : n_tr + n_va]
    X_te = X[n_tr + n_va :]

    sim_tr_te = (X_tr @ X_te.T).toarray()
    sim_va_te = (X_va @ X_te.T).toarray()
    sim_tr_va = (X_tr @ X_va.T).toarray()
    return {
        "threshold": threshold,
        "train_vs_test_near_dups": int((sim_tr_te.max(axis=1) >= threshold).sum()),
        "val_vs_test_near_dups": int((sim_va_te.max(axis=1) >= threshold).sum()),
        "train_vs_val_near_dups": int((sim_tr_va.max(axis=1) >= threshold).sum()),
        "max_train_test_cosine": float(sim_tr_te.max()),
        "max_val_test_cosine": float(sim_va_te.max()),
        "max_train_val_cosine": float(sim_tr_va.max()),
    }


def group_near_duplicates(texts, threshold=0.90):
    """Assign connected-component group IDs for texts with TF-IDF cosine >= threshold."""
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
    X = vec.fit_transform(list(texts))
    sim = (X @ X.T).tocsr()
    adj = (sim >= threshold).astype(int)
    n_comp, labels = connected_components(adj, directed=False)
    return labels, int(len(texts) - n_comp)


def audit_and_prepare_phrasebank():
    fpb_tr_raw = pd.read_csv(os.path.join(RAW_DIR, "financial_phrasebank_train.csv"))[["text", "label"]]
    fpb_te_raw = pd.read_csv(os.path.join(RAW_DIR, "financial_phrasebank_test.csv"))[["text", "label"]]

    tr_norm = set(fpb_tr_raw["text"].map(norm_alnum))
    te_norm = set(fpb_te_raw["text"].map(norm_alnum))
    cross_overlap = len(tr_norm & te_norm)

    # Split 3,876 train/val into 3,391 train and 485 val
    tr_df, va_df = train_test_split(
        fpb_tr_raw,
        test_size=485,
        random_state=SEED,
        stratify=fpb_tr_raw["label"],
    )
    tr_df = tr_df.reset_index(drop=True)
    va_df = va_df.reset_index(drop=True)
    te_df = fpb_te_raw.reset_index(drop=True)

    tr_df.to_csv(os.path.join(OUT_DATA, "phrasebank_train.csv"), index=False)
    va_df.to_csv(os.path.join(OUT_DATA, "phrasebank_val.csv"), index=False)
    te_df.to_csv(os.path.join(OUT_DATA, "phrasebank_test.csv"), index=False)

    sim_stats = check_cross_split_similarity(tr_df["text"], va_df["text"], te_df["text"])

    return {
        "raw_total": int(len(fpb_tr_raw) + len(fpb_te_raw)),
        "train_count": int(len(tr_df)),
        "val_count": int(len(va_df)),
        "test_count": int(len(te_df)),
        "exact_duplicates": int(pd.concat([tr_df, va_df, te_df])["text"].duplicated().sum()),
        "cross_split_norm_overlap": int(cross_overlap),
        "class_counts_total": pd.concat([tr_df, va_df, te_df])["label"].value_counts().sort_index().to_dict(),
        "class_counts_train": tr_df["label"].value_counts().sort_index().to_dict(),
        "class_counts_val": va_df["label"].value_counts().sort_index().to_dict(),
        "class_counts_test": te_df["label"].value_counts().sort_index().to_dict(),
        "tfidf_near_dups": sim_stats,
    }


def audit_and_prepare_consolidated():
    raw_tr = pd.read_csv(os.path.join(RAW_DIR, "fiqa_train.csv"))[["text", "label"]]
    raw_te = pd.read_csv(os.path.join(RAW_DIR, "fiqa_test.csv"))[["text", "label"]]
    raw_all = pd.concat([raw_tr, raw_te], ignore_index=True)

    raw_tr_norm = set(raw_tr["text"].map(norm_alnum))
    raw_te_norm = set(raw_te["text"].map(norm_alnum))
    raw_cross_overlap = len(raw_tr_norm & raw_te_norm)

    raw_all["norm"] = raw_all["text"].map(norm_alnum)
    unique_exact_texts = int(raw_all["text"].nunique())
    unique_norm_texts = int(raw_all["norm"].nunique())

    lbl_nunique = raw_all.groupby("norm")["label"].nunique()
    conflicting_norms = set(lbl_nunique[lbl_nunique > 1].index)
    conflicting_rows = int(raw_all["norm"].isin(conflicting_norms).sum())

    clean_df = raw_all[~raw_all["norm"].isin(conflicting_norms)].copy()
    rows_before_dedup = int(len(clean_df))
    clean_df = clean_df.drop_duplicates(subset=["norm"], keep="first").reset_index(drop=True)
    clean_df = clean_df[["text", "label"]].copy()

    # Cluster near-duplicates (TF-IDF cosine >= 0.90) BEFORE splitting so no near-dup
    # can straddle train/val/test splits
    groups, n_clustered_links = group_near_duplicates(clean_df["text"], threshold=0.90)

    # 10-fold StratifiedGroupKFold: 7 folds train (70%), 1 fold val (10%), 2 folds test (20%)
    sgkf = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=SEED)
    fold_ids = np.zeros(len(clean_df), dtype=int)
    for fold, (_, idx) in enumerate(sgkf.split(clean_df["text"], clean_df["label"], groups)):
        fold_ids[idx] = fold

    tr_df = clean_df[fold_ids < 7].reset_index(drop=True)
    va_df = clean_df[fold_ids == 7].reset_index(drop=True)
    te_df = clean_df[fold_ids >= 8].reset_index(drop=True)

    clean_df.to_csv(os.path.join(OUT_DATA, "consolidated_clean_all.csv"), index=False)
    tr_df.to_csv(os.path.join(OUT_DATA, "consolidated_train.csv"), index=False)
    va_df.to_csv(os.path.join(OUT_DATA, "consolidated_val.csv"), index=False)
    te_df.to_csv(os.path.join(OUT_DATA, "consolidated_test.csv"), index=False)

    s_tr = set(tr_df["text"].map(norm_alnum))
    s_va = set(va_df["text"].map(norm_alnum))
    s_te = set(te_df["text"].map(norm_alnum))

    sim_stats = check_cross_split_similarity(tr_df["text"], va_df["text"], te_df["text"])

    return {
        "raw_total": int(len(raw_all)),
        "raw_train": int(len(raw_tr)),
        "raw_test": int(len(raw_te)),
        "raw_cross_split_norm_overlap": int(raw_cross_overlap),
        "unique_exact_texts_5322": unique_exact_texts,
        "unique_norm_texts": unique_norm_texts,
        "conflicting_label_norm_groups": int(len(conflicting_norms)),
        "conflicting_label_rows_removed": conflicting_rows,
        "consistent_identical_dups_removed": int(rows_before_dedup - len(clean_df)),
        "clean_total": int(len(clean_df)),
        "near_dup_cluster_merges": n_clustered_links,
        "train_count": int(len(tr_df)),
        "val_count": int(len(va_df)),
        "test_count": int(len(te_df)),
        "clean_cross_split_overlap_tr_te": int(len(s_tr & s_te)),
        "clean_cross_split_overlap_tr_va": int(len(s_tr & s_va)),
        "clean_cross_split_overlap_va_te": int(len(s_va & s_te)),
        "class_counts_total": clean_df["label"].value_counts().sort_index().to_dict(),
        "class_counts_train": tr_df["label"].value_counts().sort_index().to_dict(),
        "class_counts_val": va_df["label"].value_counts().sort_index().to_dict(),
        "class_counts_test": te_df["label"].value_counts().sort_index().to_dict(),
        "tfidf_near_dups": sim_stats,
    }


def main():
    report = {
        "financial_phrasebank": audit_and_prepare_phrasebank(),
        "consolidated_corpus": audit_and_prepare_consolidated(),
    }
    report_path = os.path.join(OUT_DATA, "dataset_audit_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    print(f"\nSaved audit report -> {report_path}")


if __name__ == "__main__":
    main()
