# FinnyGAN: A GAN-Enhanced Transformer Approach for Financial Sentiment Analysis

This repository contains the source code for replicating the revised experiments of **FinnyGAN**, addressing all concerns from Reviewer 3 and Reviewer 4.

## Directory Structure
- class_conditional_gan.py: The finalized and corrected FinnyGAN pipeline that implements class-conditional GAN augmentation to address the random-label issue.
- blation_study.py: Compares FinBERT-only, FinBERT + Random Augmentation, and FinnyGAN under different synthetic sample counts.
- statistical_tests.py: Runs 10 random seeds to perform paired t-tests, Wilcoxon signed-rank tests, and bootstrap confidence intervals.
- error_analysis.py: Runs test set inference to report per-class breakdown, worst misclassifications, and learning curves.
- 
equirements.txt: Python package requirements.

## How to Run
1. Ensure your conda environment is active and Hugging Face models are cached.
2. Force offline mode to prevent SSL check errors:
   `ash
   export TRANSFORMERS_OFFLINE=1
   export HF_HUB_OFFLINE=1
   `
3. Run any experiment script:
   `ash
   python ablation_study.py
   python class_conditional_gan.py
   python statistical_tests.py
   python error_analysis.py
   `
