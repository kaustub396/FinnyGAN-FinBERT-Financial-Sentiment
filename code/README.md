# FinnyGAN: Experiment Replication Suite

This directory contains the Python implementation for replicating all dataset curation checks and experimental benchmarks reported in **FinnyGAN: A GAN-Enhanced Transformer Approach for Financial Sentiment Analysis** (*Neural Computing and Applications*, Springer Nature, Manuscript ID: NCAA-D-26-00208).

---

## Scripts Overview

| Script | Description | Paper Reference |
| :--- | :--- | :--- |
| `prepare_datasets.py` | Deduplicates and decontaminates raw CSVs, resolves conflicting-label texts, clusters TF-IDF ($\ge 0.90$) near-duplicates via `StratifiedGroupKFold`, and writes `data/dataset_audit_report.json`. | Section 3.1, Table 3 |
| `finnygan_core.py` | Core GAN generator/discriminator modules, `[2, 0, 1]` FinBERT classifier label alignment, `fork_rng` stream isolation, Paradigm A MLP, and Paradigm B E2E trainers. | Section 3, Algorithm 1 |
| `consolidated_experiments.py` | Executes the unified Algorithm 1 suite on the clean Consolidated Corpus (compute efficiency, baselines, ablations, conditional vs. random-label, 10-seed tests, and error analysis). | Sections 4.1--4.6, Tables 6--12 |
| `consolidated_10seed_suite.py` | Runs the complete 10-seed (`42--51`) evaluation across all Table 6 augmentation baselines and Table 8 synthetic budgets (`250`, `500`, `1,000`, `2,000`). | Tables 6, 8, 12 |
| `matched_transformer_benchmarks.py` | Runs matched 3-seed end-to-end comparisons (`RoBERTa-base`, `FinRoBERTa`, aligned `FinBERT-only`, `RandomAug`, `FinnyGAN-CC`) across both datasets plus 10-seed PhraseBank frozen benchmarks. | Section 4, Table 5, Fig. 2 |
| `requirements.txt` | Python library requirements. | Section 3.4 |

---

## Verified Execution Environment

* **Python**: 3.10.9
* **PyTorch**: 2.6.0+cu124
* **Transformers**: 5.13.1
* **scikit-learn**: 1.7.2
* **SciPy**: 1.15.3
* **Hardware**: NVIDIA GeForce GTX 1080 Ti (11 GB VRAM)

Install dependencies:
```bash
pip install -r requirements.txt
```

---

## Execution Instructions

From the `code/` directory:

```bash
# Optional: set offline HuggingFace cache or local FinRoBERTa DAPT checkpoint path
export HF_HUB_OFFLINE=1
export FINROBERTA_PATH=/path/to/finroberta-dapt

# 1. Unified Consolidated Corpus experiments (Tables 6-12 & error analysis)
python consolidated_experiments.py

# 2. Full 10-seed Table 6 & Table 8 benchmarks (Seeds 42-51)
python consolidated_10seed_suite.py

# 3. Matched Table 5 transformer benchmarks across PhraseBank & Consolidated (Seeds 42-44)
python matched_transformer_benchmarks.py
```

All clean partition files (`data/phrasebank_*.csv` and `data/consolidated_*.csv`) are included directly in `data/`, so benchmark scripts run without needing raw external datasets. To regenerate partitions from raw files, set `FINNYGAN_RAW_DIR` to the directory containing the raw CSVs and run `python prepare_datasets.py`.
