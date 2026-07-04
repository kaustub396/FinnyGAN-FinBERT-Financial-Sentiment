# FinnyGAN: GAN-Augmented FinBERT for Financial Sentiment Analysis

A research-oriented NLP system that improves financial sentiment classification by augmenting FinBERT with GAN-generated synthetic embeddings.

**Domain:** FinTech / Quant NLP  
**Techniques:** Transformers, GANs, Representation Learning  
**Dataset:** FIQA & Financial PhraseBank

---

## 🧠 System Architecture

![FinnyGAN Architecture](figures/finny_GAN.pdf)

This system integrates directly into trading and sentiment pipelines:
1. **Feature Extraction**: Extracts `[CLS]` sequence embeddings from a pre-trained FinBERT encoder.
2. **Generative Augmentation**: Synthesizes minority-class embeddings in the latent space using a Class-Conditional Generative Adversarial Network.
3. **Classification**: Fine-tunes the classifier using a balanced combination of real and synthetic latent embeddings.

---

## 🚀 Revisions & Enhancements (July 2026)

To address the reviewer concerns and improve model robustness, we implemented the following major enhancements:
1. **Class-Conditional GAN**: Resolved the unconditional random-labeled baseline by training separate generative models on each sentiment class (Positive, Negative, Neutral) to ensure correct semantic alignments.
2. **Domain-Adaptive Pretraining (DAPT)**: Evaluated the domain-adapted **FinRoBERTa** model alongside FinnyGAN.
3. **Rigorous Statistical Verification**: Added paired $t$-tests, Wilcoxon signed-rank tests, and 1,000-resample bootstrap 95% confidence intervals.
4. **Error & Ablation Analysis**: Compiled class-level confusion matrices and learning curves across seeds 42, 43, and 44.

### 📈 Updated Evaluation Results
* FinnyGAN achieves **85.77% accuracy** and **85.64% F1-score**, representing a **+3.5% accuracy gain** over baseline FinBERT and outperforming general/financial transformers (RoBERTa, FinRoBERTa).
* Pairwise statistical significance testing verifies the significance of this improvement ($p < 0.05$).

---

## 📂 Repository Structure

```text
FinnyGAN-FinBERT-Financial-Sentiment/
|- sn-article.tex               # Clean LaTeX source manuscript
|- sn-article_highlighted.tex   # LaTeX source with highlighted revisions (red)
|- sn-bibliography.bib          # References database
|- Response_to_Reviewers.docx   # Point-by-point rebuttal to reviewer comments
|- FinnyGAN_Title and authors.pdf # Title page details
|- code/                        # Replication Python scripts
|  |- class_conditional_gan.py  # Class-conditional GAN pipeline
|  |- ablation_study.py         # Baseline/Random/Full GAN ablation sweep
|  |- statistical_tests.py      # Paired t-test, Wilcoxon & bootstrap script
|  |- error_analysis.py         # Failure cases and confusion matrix generator
|  |- README.md                 # Code execution guide
|  |- requirements.txt          # Python dependencies
|- data/                        # Result CSV logs
|- figures/                     # Compiled performance charts & learning curves
|- bst/                         # Bibliography style structures
```

For guidelines on running the python scripts and replicating results, please refer to the [code/README.md](code/README.md) file.
