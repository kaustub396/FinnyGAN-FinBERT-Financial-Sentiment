# FinnyGAN: Experiment Replication Suite

This directory contains the Python scripts for replicating all empirical evaluations and revised experiments of **FinnyGAN: A GAN-Enhanced Transformer Approach for Financial Sentiment Analysis** (*Neural Computing and Applications*, Springer Nature, Manuscript ID: NCAA-D-26-00208).

---

## 📂 Directory Structure

| Script | Description | Relevant Section in Paper |
| :--- | :--- | :--- |
| `class_conditional_gan.py` | Full FinnyGAN training pipeline: extracts 768-d FinBERT embeddings, trains class-conditional GANs on minority/majority classes, generates synthetic embeddings ($N_{\text{synth}}=250$), and fine-tunes the classifier. | Section 3.2 & Section 4.1 |
| `ablation_study.py` | Systematic ablation across FinBERT-only, FinBERT + Gaussian Random Augmentation, and FinnyGAN with sample volume sweep ($N_{\text{synth}} \in [250, 500, 1000, 2000]$). | Section 4.2, Table 7 |
| `augmentation_baselines.py` | Benchmarks embedding-space augmentation techniques: SMOTE, Mixup, and Variational Autoencoders (VAE) vs. FinnyGAN on FiQA. | Section 4.3, Table 8 |
| `compute_efficiency.py` | Profiles wall-clock runtime, processor load (CPU/GPU), and peak VRAM allocation across all augmentation methods. | Section 4.3, Table 9 |
| `statistical_tests.py` | Executes 10-seed (seeds 42–51) stratified cross-run evaluation: paired $t$-tests, Wilcoxon signed-rank tests, and 1,000-resample bootstrap 95% confidence intervals. | Section 4.4, Table 10 |
| `error_analysis.py` | Detailed per-class precision, recall, and F1 breakdowns, misclassification audit, and analysis of neutral-class boundary ambiguity. | Section 4.5, Table 11 |
| `requirements.txt` | Pinned Python dependencies for exact environment replication. | Section 3.4 |

---

## ⚙️ Environment & Dependencies

* **Python**: 3.10.12
* **PyTorch**: 2.1.2 (CUDA 12.1)
* **Transformers**: 4.35.2
* **scikit-learn**: 1.3.2
* **SciPy**: 1.11.3

To install dependencies:
```bash
pip install -r requirements.txt
```

---

## 🚀 Execution Instructions

1. Activate your virtual environment or conda environment:
   ```bash
   conda activate finnygan
   ```
2. If running on an air-gapped or offline server with pre-cached models:
   ```bash
   export TRANSFORMERS_OFFLINE=1
   export HF_HUB_OFFLINE=1
   ```
3. Run the scripts individually:
   ```bash
   # 1. Main Class-Conditional FinnyGAN Pipeline
   python class_conditional_gan.py

   # 2. Ablation Study & Sample Count Optimization
   python ablation_study.py

   # 3. Augmentation Baselines (SMOTE, Mixup, VAE)
   python augmentation_baselines.py

   # 4. Computational Efficiency Profiling
   python compute_efficiency.py

   # 5. 10-Seed Statistical Hypothesis Testing
   python statistical_tests.py

   # 6. Error & Misclassification Analysis
   python error_analysis.py
   ```
