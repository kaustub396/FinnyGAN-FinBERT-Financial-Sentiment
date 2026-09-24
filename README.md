# FinnyGAN: GAN-Augmented FinBERT for Financial Sentiment Analysis

A research-oriented NLP system that improves financial sentiment classification by augmenting FinBERT with GAN-generated synthetic embeddings directly in latent representation space.

**Domain:** FinTech / Quantitative NLP  
**Techniques:** Transformers, Class-Conditional GANs, Embedding-Space Representation Learning  
**Datasets:** FiQA & Financial PhraseBank  
**Manuscript:** *Neural Computing and Applications* (Springer Nature, Manuscript ID: NCAA-D-26-00208)

---

## 🧠 System Architecture

The FinnyGAN architecture operates strictly in the continuous 768-dimensional latent representation space:
1. **Feature Extraction**: Extracts `[CLS]` latent embeddings from a pretrained FinBERT encoder without modifying discrete token sequences.
2. **Generative Augmentation**: Synthesizes minority-class embeddings in latent space using class-dedicated Generators and Discriminators.
3. **Classifier Fine-Tuning**: Trains the downstream classification head on the combined distribution of authentic and synthetic embeddings.

---

## 🚀 Revisions & Enhancements (Review 2 Suite)

To address all reviewer concerns with complete empirical transparency, the repository incorporates:
1. **Class-Conditional Latent GANs**: Dedicated generative models trained per sentiment class (Positive, Negative, Neutral) to prevent label-semantic misalignment.
2. **Augmentation Baselines Comparison**: Comprehensive benchmarking against classical (SMOTE, Mixup) and generative (VAE) embedding augmentation techniques.
3. **Computational Efficiency Profiling**: Empirical profiling of wall-clock training time, processor utilization (CPU/GPU), and peak VRAM consumption across all augmentation regimes.
4. **10-Seed Statistical Verification**: Rigorous hypothesis testing across 10 random seeds (42–51) via paired $t$-tests, Wilcoxon signed-rank tests, and 1,000-resample bootstrap 95% confidence intervals.
5. **Per-Class Error & Boundary Dynamics**: Systematic audit of classification boundaries, confusion matrices, and the neutral-class ambiguity bottleneck.

---

## 📂 Repository Structure

```text
FinnyGAN-FinBERT-Financial-Sentiment/
├── code/
│   ├── class_conditional_gan.py    # Main class-conditional FinnyGAN pipeline
│   ├── ablation_study.py           # Ablation sweep across synthetic sample sizes
│   ├── augmentation_baselines.py   # SMOTE, Mixup, VAE vs. FinnyGAN benchmarks
│   ├── compute_efficiency.py       # Wall-clock, CPU/GPU & VRAM profiling
│   ├── statistical_tests.py        # 10-seed paired t-test, Wilcoxon & bootstrap
│   ├── error_analysis.py           # Per-class metrics & misclassification audit
│   ├── requirements.txt            # Pinned environment dependencies
│   └── README.md                   # Step-by-step replication guide
├── data/
│   ├── ablation_results.csv        # Ablation study raw results
│   ├── augmentation_baselines.csv  # Augmentation baselines metrics (Table 8)
│   ├── compute_efficiency.csv      # Compute & memory benchmarks (Table 9)
│   ├── conditional_gan_results.csv # Class-conditional evaluation results
│   ├── error_analysis.csv          # Per-class error breakdown data
│   └── statistical_significance.csv# 10-seed hypothesis test data (Table 10)
└── figures/
    ├── ablation_chart.png          # Synthetic volume ablation curves
    ├── conditional_gan_comparison.png # Comparison against baseline
    ├── error_analysis.png          # Per-class performance & error plots
    ├── significance_boxplot.png    # 10-seed distribution boxplots
    └── finny_GAN.png               # Conceptual architectural schema
```

---

## 🛠️ Replication Guide

For detailed execution instructions and dependency requirements, please refer to [`code/README.md`](code/README.md).
