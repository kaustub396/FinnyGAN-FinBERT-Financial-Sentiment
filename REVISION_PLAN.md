# FinnyGAN Revision Plan — NCAA-D-26-00208

## Project Context

**Paper:** FinnyGAN: A GAN-Enhanced Transformer Approach for Financial Sentiment Analysis  
**Journal:** NCAA (Neural Computing and Applications)  
**Manuscript ID:** NCAA-D-26-00208  
**Verdict:** Major Revision (Substantial)

### File Locations

| Asset | Path |
|-------|------|
| LaTeX manuscript | `C:\Users\EV-Car\Downloads\NCAA-D-26-00208\sn-article.tex` |
| Bibliography | `C:\Users\EV-Car\Downloads\NCAA-D-26-00208\sn-bibliography.bib` |
| Main notebook (latest) | `C:\Users\EV-Car\FinnyGAN.ipynb` |
| Baseline FinBERT script | `C:\Users\EV-Car\FinBert.py` |
| Training data | `E:\Research-8177\fiqa_train.csv` |
| Test data | `E:\Research-8177\fiqa_test.csv` |
| Saved FinBERT model | `E:\Research-8177\finbert_fiqa_final\` |
| GAN weights | `E:\Research-8177\generator.pt`, `E:\Research-8177\attn_discriminator.pt` |

### Local Setup (for the Qwen2.5-Coder 14B agent)

- **GPU:** GTX 1080 Ti (11 GB VRAM)
- **Python env:** `finbert` conda env
- **Key libraries:** PyTorch, Transformers, scikit-learn, pandas, matplotlib, seaborn, scipy
- **Context limit:** 8192 tokens — keep prompts short and focused

> [!IMPORTANT]
> **Before starting any code task**, always activate the conda environment:
> ```
> conda activate finbert
> ```

---

## Phase 0: Setup a Revision Working Directory

Before touching anything, create an isolated workspace.

```powershell
mkdir E:\Research-8177\FinnyGAN_Review1
xcopy "C:\Users\EV-Car\Downloads\NCAA-D-26-00208\*" "E:\Research-8177\FinnyGAN_Review1\" /E /I
copy "C:\Users\EV-Car\FinnyGAN.ipynb" "E:\Research-8177\FinnyGAN_Review1\"
copy "C:\Users\EV-Car\FinBert.py" "E:\Research-8177\FinnyGAN_Review1\"
```

All subsequent work happens inside `E:\Research-8177\FinnyGAN_Review1\`.

---

## Phase 1: Code Experiments (Run These FIRST)

### Task 1.1 — Ablation Study ⭐ CRITICAL (Reviewer #3, Concern #3)

**Goal:** Prove that GAN augmentation actually helps by comparing:
1. **FinBERT-only** (no GAN, no augmentation)
2. **FinBERT + Random Augmentation** (random embeddings instead of GAN)
3. **FinnyGAN** (full pipeline)

**Create file:** `E:\Research-8177\FinnyGAN_Review1\ablation_study.py`

# Experiment 2: FinBERT + Random Augmentation
#   - Generate 1000 random N(0,1) embeddings of dim 768
#   - Fine-tune FinBERT on real + random, evaluate
#
# Experiment 3: FinnyGAN (existing pipeline)
#   - Run existing FinnyGAN pipeline, evaluate
#
# Also vary synthetic sample count: [250, 500, 1000, 2000, 4000]
# Record: Accuracy, Precision, Recall, F1 for each config
# Run each config with 3 seeds (42, 43, 44) and report mean ± std
#
# Save results to: E:\Research-8177\FinnyGAN_Review1\data\ablation_results.csv
```

> [!WARNING]
> The existing `SyntheticDataset` assigns **random labels** (`torch.randint`). This is a fundamental flaw that both reviewers may catch. For the ablation, you MUST also test a **class-conditional GAN** variant where synthetic embeddings are generated per-class. This is discussed further in Task 1.5.

### Task 1.2 — Multi-Dataset Evaluation (Reviewer #3, Concern #4)

**Goal:** Evaluate on at least 2 datasets beyond Financial PhraseBank.

**Datasets to use:**
1. **Financial PhraseBank** (already done — `agree_50` split, ~4840 samples)
2. **FiQA Sentiment** (already have `fiqa_train.csv` and `fiqa_test.csv` at `E:\Research-8177\`)
3. **Twitter Financial News Sentiment** (download from HuggingFace: `zeroshot/twitter-financial-news-sentiment`)

**Create file:** `E:\Research-8177\FinnyGAN_Review1\multi_dataset_eval.py`

```python
# For each dataset:
#   1. Load and preprocess
#   2. Train FinBERT-only baseline
#   3. Train FinnyGAN
#   4. Record all 4 metrics + confusion matrix
#   5. Save results to data/multi_dataset_results.csv
```

### Task 1.3 — Statistical Significance Testing (Reviewer #3, Concern #6; Reviewer #4)

**Goal:** Prove the ~3.5% improvement is statistically meaningful.

**Create file:** `E:\Research-8177\FinnyGAN_Review1\statistical_tests.py`

```python
# 1. Run FinnyGAN and best baseline (FinRoBERTa) each with 10 different seeds
# 2. Collect accuracy and F1 arrays (length 10 each)
# 3. Perform:
#    a. Paired t-test (scipy.stats.ttest_rel)
#    b. Wilcoxon signed-rank test (scipy.stats.wilcoxon)
#    c. Bootstrap 95% confidence intervals (1000 resamples)
# 4. Report p-values and confidence intervals
# 5. Save to data/statistical_significance.csv
```

### Task 1.4 — Proper Baseline Tuning for RoBERTa (Reviewer #3, Concern #5)

**Goal:** Fix the suspiciously low RoBERTa score (~0.59). Either:
- Properly tune RoBERTa on PhraseBank (NOT FiQA), OR
- Clearly document that RoBERTa was tested cross-domain on FiQA intentionally

**Create file:** `E:\Research-8177\FinnyGAN_Review1\fix_roberta_baseline.py`

```python
# Option A (recommended): Fine-tune RoBERTa on PhraseBank
#   from transformers import RobertaTokenizer, RobertaForSequenceClassification
#   Fine-tune for 3 epochs, LR=2e-5, same split as FinBERT
#   Report updated metrics
#
# Option B: Keep cross-domain but EXPLICITLY state it in the paper
#   Add a footnote: "RoBERTa was evaluated in a zero-shot cross-domain
#   setting on FiQA to demonstrate the challenge of domain transfer."
```

### Task 1.5 — Fix the Random Label Bug in SyntheticDataset ⭐ CRITICAL

**Current code (line 113 of FinnyGAN.ipynb):**
```python
self.synthetic_labels = torch.randint(0, num_labels, (len(synthetic_embeddings),), dtype=torch.long)
```

> [!CAUTION]
> This assigns **completely random labels** to GAN-generated embeddings. This means the GAN augmentation is essentially adding noise to the classifier. The fact that FinnyGAN still improves over baselines suggests the embedding-space regularization alone helps, but this is a major methodological weakness.

**Fix:** Implement **class-conditional generation**:
```python
# For each class c in {0, 1, 2}:
#   1. Extract real embeddings belonging to class c
#   2. Train a separate GAN (or use a conditional GAN) on those embeddings
#   3. Generate synthetic embeddings with the CORRECT label c
```

This fix alone could significantly boost FinnyGAN's performance and is a genuine methodological contribution.

### Task 1.6 — Error Analysis (Reviewer #3, Concern #8)

**Create file:** `E:\Research-8177\FinnyGAN_Review1\error_analysis.py`

```python
# 1. Run FinnyGAN inference on test set, collect all predictions
# 2. Identify misclassified samples
# 3. Analyze:
#    a. Which class pairs are most confused? (confusion matrix already done)
#    b. What is the average sentence length of misclassified vs correct?
#    c. Are there specific financial terms that cause errors?
#    d. Show 5-10 example misclassifications with explanations
# 4. Generate a learning curve plot (train loss vs epoch)
# 5. Save figures to E:\Research-8177\FinnyGAN_Review1\figures\
```

---

## Phase 2: Manuscript Revisions (After ALL experiments complete)

> [!IMPORTANT]
> Use the `\revised{...}` tag system. Add to the preamble:
> ```latex
> \usepackage{color}
> \newcommand{\revised}[1]{\textcolor{red}{#1}}
> ```

### Task 2.1 — Rewrite Novelty Statement (Reviewer #3 Concern #1; Reviewer #4)

**File:** `sn-article.tex`, lines ~121 (Abstract) and ~179 (end of Related Work)

**What to change:**
- Remove the phrase "baseline system" from the abstract and related work
- Add a clear 3-point novelty statement:
  1. **Architectural:** Class-conditional GAN for embedding-space augmentation (after fixing Task 1.5)
  2. **Training:** Alternating real/synthetic batch training with progressive unfreezing
  3. **Empirical:** First systematic ablation of GAN-augmented transformers for financial sentiment across multiple datasets

### Task 2.2 — Strengthen Methodology Section (Reviewer #3 Concern #2; Reviewer #4)

**File:** `sn-article.tex`, lines 320–514

**What to add:**
- Explain WHY embedding-space augmentation works (distributional smoothing argument)
- Add GAN training stability discussion (D/G loss curves, mode collapse checks)
- Justify noise dimension (100), embedding dimension (768 = BERT hidden size), and synthetic sample count (via ablation from Task 1.1)
- Add the class-conditional generation as the key technical innovation

### Task 2.3 — Add Ablation Study Section (Reviewer #3 Concern #3)

**File:** `sn-article.tex`, add new subsection after Results table

**New subsection:** `\subsection{Ablation Study}`

**Content:**
- Table: FinBERT-only vs FinBERT+Random vs FinnyGAN (from Task 1.1)
- Table: Effect of synthetic sample count [250, 500, 1000, 2000, 4000]
- Figure: Learning curves for each variant
- Discussion of what each component contributes

### Task 2.4 — Add Multi-Dataset Results (Reviewer #3 Concern #4)

**File:** `sn-article.tex`, add new subsection

**New subsection:** `\subsection{Cross-Dataset Generalization}`

**Content:**
- Table: Performance on PhraseBank, FiQA, Twitter Financial News
- Discussion of why performance varies across datasets

### Task 2.5 — Fix/Update Baselines Table (Reviewer #3 Concern #5)

**File:** `sn-article.tex`, Table at line 517

**What to change:**
- Update RoBERTa results (either re-tuned or clearly labeled as cross-domain)
- Add at least 1 recent strong baseline (e.g., a 2024 financial NLP model from literature)
- Add a "Recent LLM" baseline if feasible (e.g., FinGPT or GPT-3.5 zero-shot)

### Task 2.6 — Add Statistical Significance Section (Reviewer #3 Concern #6; Reviewer #4)

**File:** `sn-article.tex`, add new subsection

**New subsection:** `\subsection{Statistical Significance}`

**Content:**
- Table: Mean ± std across 10 seeds for FinnyGAN vs FinRoBERTa
- Paired t-test p-value, Wilcoxon p-value
- Bootstrap 95% CI for the accuracy and F1 difference

### Task 2.7 — Remove/Reduce Speculative Applications (Reviewer #3 Concern #7; Reviewer #4)

**File:** `sn-article.tex`, lines 609–733

> [!CAUTION]
> This is the biggest immediate fix. Lines 609–733 contain ~125 lines of speculative content about market risk, credit scoring, and VaR that is **not supported by any experiment**. Both reviewers flagged this.

**Action:**
- **DELETE** the entire "Enterprise Applications" block (lines 609–733)
- **DELETE** Table `tab:market_data` (line 643) and Table `tab:loan_data` (line 694)
- **REPLACE** with a short 1-paragraph "Future Applications" note in the Conclusion:
  ```latex
  \revised{The embedding-space augmentation framework demonstrated in this work 
  has potential applications beyond sentiment classification, including market risk 
  scenario generation and credit risk modeling. However, these extensions require 
  independent experimental validation and are left for future work.}
  ```

### Task 2.8 — Improve Error Analysis (Reviewer #3 Concern #8)

**File:** `sn-article.tex`, add to Results section

**Content (from Task 1.6):**
- Per-class precision/recall breakdown table
- Qualitative error examples
- Discussion of failure modes

### Task 2.9 — Replace Visualizations (Reviewer #3 Concern #9; Reviewer #4)

**File:** `sn-article.tex`

**REMOVE:**
- Topographic plots (Fig at line 577, `T_Acc.png`, `T_F1.png`, `T_Precs.png`, `T_Recall.png`)
- All the text explaining topographic plots (lines 594–596)
- Radar chart (Fig at line 598, `Radar.png`) and its explanation (lines 606–607)

**REPLACE WITH:**
- Learning curve plot (train/val loss vs epoch) — from Task 1.6
- Ablation bar chart (FinBERT vs FinBERT+Random vs FinnyGAN) — from Task 1.1
- GAN training loss plot (D_loss and G_loss vs epoch)

### Task 2.10 — Fix Writing Issues (Minor Comments from Both Reviewers)

**File:** `sn-article.tex`

| Issue | Action |
|-------|--------|
| "baseline system" (line 179) | Remove or replace with "extensible framework" |
| Inconsistent naming: FinnyGAN, Finny-GAN, FinRoBERTa, FinRoberta | Standardize to **FinnyGAN** and **FinRoBERTa** everywhere |
| Introduction too long (lines 142–166) | Cut by ~30%, remove redundant examples |
| Methodology mixes background and contribution | Move GAN background (lines 353–409) to Related Work |
| Missing: random seeds, software versions, class distributions | Add a "Reproducibility" paragraph in Training Configuration |
| Verbose/repetitive text throughout | Tighten globally, aim to reduce paper length by ~2 pages |

### Task 2.11 — Update Related Work (Reviewer #4)

**File:** `sn-article.tex`, Section 2 (lines 168–315)

**Add citations to:**
- Recent GAN+Transformer hybrid works (2023–2025)
- Recent financial sentiment analysis papers
- Adversarial augmentation for NLP

---

## Phase 3: Final Deliverables

### Task 3.1 — Create Highlighted + Clean PDFs

Same approach as the HMM-GPα paper:
- `sn-article.tex` → clean version (`\newcommand{\revised}[1]{#1}`)
- `sn-article_highlighted.tex` → red highlights (`\newcommand{\revised}[1]{\textcolor{red}{#1}}`)

### Task 3.2 — Write Response to Reviewers

Create `E:\Research-8177\FinnyGAN_Review1\Response_to_Reviewers.docx` using the same green-text format as the HMM-GPα response.

### Task 3.3 — Prepare Code Repository

Create a clean GitHub-ready folder structure:
```
E:\Research-8177\FinnyGAN_Review1\code\
├── finnygan_main.py          # Main FinnyGAN pipeline (cleaned from notebook)
├── ablation_study.py         # Ablation experiments
├── multi_dataset_eval.py     # Cross-dataset evaluation
├── statistical_tests.py      # Statistical significance
├── error_analysis.py         # Error analysis + visualizations
├── requirements.txt          # torch, transformers, scikit-learn, etc.
└── README.md                 # How to reproduce
```

---

## Execution Order for the Local Agent (Qwen2.5-Coder 14B)

> [!TIP]
> Feed these tasks **one at a time** to the Qwen agent. Each task fits within 8192 context. Copy the relevant section above and say "Implement this task."

```
Step 1:  Phase 0 — Setup working directory
Step 2:  Task 1.5 — Fix random label bug (CRITICAL, affects all downstream)
Step 3:  Task 1.1 — Ablation study
Step 4:  Task 1.4 — Fix RoBERTa baseline
Step 5:  Task 1.2 — Multi-dataset evaluation
Step 6:  Task 1.3 — Statistical significance tests
Step 7:  Task 1.6 — Error analysis + new figures
Step 8:  Task 2.7 — Remove speculative sections (biggest paper change)
Step 9:  Task 2.9 — Replace bad visualizations
Step 10: Task 2.1 — Rewrite novelty statement
Step 11: Task 2.2 — Strengthen methodology
Step 12: Task 2.3–2.6 — Add new results sections
Step 13: Task 2.8, 2.10, 2.11 — Polish writing
Step 14: Phase 3 — Final deliverables
```

---

## Quick Reference: Reviewer Concern → Task Mapping

| Reviewer | Concern | Task(s) | Priority |
|----------|---------|---------|----------|
| R3-1 | Lack of novelty | 2.1, 1.5 | HIGH |
| R3-2 | Weak methodology | 2.2, 1.5 | HIGH |
| R3-3 | Missing ablation | 1.1, 2.3 | CRITICAL |
| R3-4 | Single dataset | 1.2, 2.4 | HIGH |
| R3-5 | Bad baselines | 1.4, 2.5 | MEDIUM |
| R3-6 | No statistical tests | 1.3, 2.6 | HIGH |
| R3-7 | Overstated claims | 2.7 | HIGH |
| R3-8 | Weak results analysis | 1.6, 2.8 | MEDIUM |
| R3-9 | Bad visualizations | 2.9 | MEDIUM |
| R4-1 | Novelty unclear | 2.1 | HIGH |
| R4-2 | GAN training unclear | 2.2 | HIGH |
| R4-3 | Related work gaps | 2.11 | MEDIUM |
| R4-4 | Statistical testing | 1.3, 2.6 | HIGH |
| R4-5 | Speculative sections | 2.7 | HIGH |
| R4-6 | Bad visualizations | 2.9 | MEDIUM |
| R4-7 | Missing reproducibility | 2.10 | MEDIUM |
| R4-8 | Writing/terminology | 2.10 | LOW |
