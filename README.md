# FinnyGAN: GAN-Enhanced Transformer for Financial Sentiment Analysis

A research-oriented NLP framework that regularizes financial sentiment classification by augmenting frozen 768-dimensional FinBERT `[CLS]` embeddings with class-conditional Generative Adversarial Networks (GANs) directly in latent representation space.

**Domain:** FinTech / Quantitative NLP  
**Techniques:** Transformers, Class-Conditional GANs, Domain-Adaptive Pre-Training (DAPT), Embedding-Space Regularization  
**Datasets:** Financial PhraseBank (`4,846` sentences) & Clean Consolidated Corpus (`4,805` zero-conflict texts)  
**Manuscript:** *Neural Computing and Applications* (Springer Nature, Manuscript ID: NCAA-D-26-00208)

---

## System Architecture

The FinnyGAN framework separates representation extraction from adversarial feature synthesis in continuous 768-D latent space:
1. **Frozen Latent Extraction**: Extracts static `[CLS]` embeddings (`dim = 768`) from an index-aligned `yiyanghkust/finbert-tone` encoder without modifying discrete text tokens.
2. **Class-Conditional Synthesis**: Trains dedicated 3-layer MLP generator--discriminator pairs $\{G_c, D_c\}$ per class (`Negative`, `Neutral`, `Positive`) from 100-D Gaussian noise strictly on the training split.
3. **Downstream Classification**: Pools authentic training embeddings with fixed synthetic latents ($N_{\text{synth}} = 1{,}000$ total, proportional to class priors) to train a 2-layer MLP classifier head ($768 \to 256 \to 3$, Algorithm 1), alongside matched end-to-end transformer benchmarks (Table 5).

---

## Key Components & Benchmarks

- **Zero-Leakage Dataset Curation**: Reconciles the 5,842-row multi-source compilation (`5,322` unique strings) by removing `514` contradictory-label text groups (`1,028` rows), `9` consistent duplicates, and `169` raw cross-split leaked strings, followed by TF-IDF ($\ge 0.90$) `StratifiedGroupKFold` splitting (`3,362 / 483 / 960`) alongside standalone Financial PhraseBank (`3,391 / 485 / 970`).
- **Matched Transformer Evaluation (Table 5)**: Identical splits, aligned labels (`[2, 0, 1]`), isolated RNG (`fork_rng`), and `AdamW(lr=2e-5, epochs=3)` across `RoBERTa-base`, `FinRoBERTa` (`DAPT`, achieving `0.8192` PhraseBank / `0.9101` Consolidated accuracy), `FinBERT-only`, `FinBERT+RandomAug`, and two-stage `FinnyGAN-CC (E2E)`.
- **10-Seed Augmentation, Ablation & Significance Benchmarks (Tables 6--12)**: Evaluates Algorithm 1 across deterministic seeds `42--51` against `SMOTE`, `Mixup`, `VAE`, `RandomAug`, and `FinnyGAN-RandomLabel` (`FinnyGAN-CC (1,000)` improves accuracy over `FinBERT-only` at `0.8293 vs. 0.8251`, $p = 0.0071$, and weighted-F1 at `0.8266 vs. 0.8212`, $p = 0.0025$), plus solo GPU compute/VRAM benchmarks and per-class error analysis highlighting the minority Negative recall bottleneck (`50.00%`, $F_1 = 0.5905$, $N = 62$).

---

## Repository Structure

```text
FinnyGAN-FinBERT-Financial-Sentiment/
├── code/
│   ├── prepare_datasets.py              # Dataset provenance, deduplication & TF-IDF leakage audit
│   ├── finnygan_core.py                 # Shared GANs, aligned FinBERT loader, fork_rng & Paradigm A/B trainers
│   ├── consolidated_experiments.py      # Consolidated Corpus suite (Tables 6-12 & error analysis)
│   ├── consolidated_10seed_suite.py     # 10-seed (42-51) Table 6 & Table 8 extensions
│   ├── matched_transformer_benchmarks.py# Matched Table 5 E2E & PhraseBank benchmarks + Seed-42 CMs
│   ├── requirements.txt                 # Environment dependencies
│   └── README.md                        # Replication instructions
├── data/
│   ├── phrasebank_{train,val,test}.csv  # Clean Financial PhraseBank split (3,391 / 485 / 970)
│   ├── consolidated_{train,val,test}.csv# Zero-leakage Consolidated Corpus split (3,362 / 483 / 960)
│   ├── dataset_audit_report.json        # Machine-readable deduplication & similarity audit metrics
│   ├── table5_*.csv                     # Matched E2E & PhraseBank 10-seed frozen summaries
│   ├── augmentation_baselines_10seed_clean*.csv
│   ├── ablation_10seed_clean*.csv
│   ├── conditional_*clean*.csv
│   ├── statistical_significance_clean.csv
│   ├── compute_efficiency_clean*.csv
│   ├── error_analysis_clean.csv
│   └── qualitative_examples_clean.csv
└── figures/
    ├── finny_GAN.png                    # FinnyGAN architecture schematic
    ├── phrasebank_*_seed42_cm.png       # PhraseBank Seed-42 matched confusion matrices
    ├── consolidated_*_seed42_cm.png     # Consolidated Seed-42 matched confusion matrices
    ├── augmentation_baselines_10seed_clean.png
    ├── ablation_chart_clean.png
    ├── conditional_gan_comparison_clean.png
    ├── compute_efficiency_clean.png
    ├── significance_boxplot_clean.png
    └── error_analysis_clean.png
```

---

## Replication Guide

For step-by-step execution commands and environment details, see [`code/README.md`](code/README.md).
