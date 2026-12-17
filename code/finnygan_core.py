"""
Shared Core Module for FinnyGAN FinnyGAN Experiments
=====================================================
Implements:
  - Deterministic seeding
  - 3-layer MLP Generator (100 -> 512 -> 1024 -> 768) & Discriminator (768 -> 512 -> 256 -> 1)
  - Frozen FinBERT [CLS] embedding extraction (zero test/val leakage)
  - Class-conditional GAN training (per-class G_c, D_c with proportional class budgets)
  - Unconditional GAN training (for Random-Label ablation in Table 9)
  - Paradigm A: Frozen Feature Extraction + 2-layer MLP head (768 -> 256 -> 3)
  - Paradigm B: Two-Stage Hybrid (End-to-End real batches + Fixed Synthetic head-only batches)
"""

import os
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from transformers import BertTokenizer, BertModel, BertForSequenceClassification
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix

_LOCAL_ONLY = os.environ.get("HF_HUB_OFFLINE", "0") == "1"

BASE_MODEL = "yiyanghkust/finbert-tone"
EMBED_DIM = 768
NOISE_DIM = 100
NUM_LABELS = 3
MAX_LEN = 128
BATCH_SIZE = 16
EPOCHS = 3
LR = 2e-5
GAN_EPOCHS = 50
GAN_LR = 2e-4


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class Generator(nn.Module):
    """3-layer MLP Generator: 100 -> 512 -> 1024 -> 768."""

    def __init__(self, noise_dim: int = NOISE_DIM, embed_dim: int = EMBED_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(noise_dim, 512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, 1024),
            nn.LeakyReLU(0.2),
            nn.Linear(1024, embed_dim),
        )

    def forward(self, z):
        return self.net(z)


class Discriminator(nn.Module):
    """3-layer MLP Discriminator: 768 -> 512 -> 256 -> 1."""

    def __init__(self, embed_dim: int = EMBED_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim, 512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.net(x)


class FrozenMLPClassifier(nn.Module):
    """2-layer MLP classification head (768 -> 256 -> 3) for Paradigm A benchmarks."""

    def __init__(self, embed_dim: int = EMBED_DIM, num_labels: int = NUM_LABELS):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, num_labels),
        )

    def forward(self, x):
        return self.net(x)


def load_tokenizer(model_name: str = BASE_MODEL):
    return BertTokenizer.from_pretrained(model_name, local_files_only=_LOCAL_ONLY)


def tokenize_texts(texts, tokenizer, max_len: int = MAX_LEN):
    enc = tokenizer(
        list(texts),
        padding="max_length",
        truncation=True,
        max_length=max_len,
        return_tensors="pt",
    )
    return enc["input_ids"], enc["attention_mask"]


def extract_cls_embeddings(texts, tokenizer, device, batch_size: int = 32, model_name: str = BASE_MODEL):
    """Extract frozen [CLS] embeddings from the initial FinBERT encoder (training split only)."""
    encoder = BertModel.from_pretrained(model_name, local_files_only=_LOCAL_ONLY).to(device).eval()
    ids, masks = tokenize_texts(texts, tokenizer)
    loader = DataLoader(TensorDataset(ids, masks), batch_size=batch_size, shuffle=False)
    chunks = []
    with torch.no_grad():
        for b_ids, b_masks in loader:
            out = encoder(b_ids.to(device), attention_mask=b_masks.to(device))
            chunks.append(out.last_hidden_state[:, 0, :].cpu())
    del encoder
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return torch.cat(chunks, dim=0)


def _train_single_gan(embeddings: torch.Tensor, seed: int, device, gan_epochs: int = GAN_EPOCHS):
    set_seed(seed)
    G = Generator(NOISE_DIM, EMBED_DIM).to(device)
    D = Discriminator(EMBED_DIM).to(device)
    opt_g = torch.optim.Adam(G.parameters(), lr=GAN_LR, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(D.parameters(), lr=GAN_LR, betas=(0.5, 0.999))
    criterion = nn.BCELoss()

    if len(embeddings) < 2:
        G.eval()
        return G

    bs = min(64, len(embeddings))
    loader = DataLoader(TensorDataset(embeddings), batch_size=bs, shuffle=True, drop_last=True)
    G.train()
    D.train()
    for _ in range(gan_epochs):
        for (real_batch,) in loader:
            real_batch = real_batch.to(device)
            cur_bs = real_batch.size(0)
            real_lbl = torch.ones(cur_bs, 1, device=device)
            fake_lbl = torch.zeros(cur_bs, 1, device=device)

            z = torch.randn(cur_bs, NOISE_DIM, device=device)
            fake = G(z).detach()
            loss_d = criterion(D(real_batch), real_lbl) + criterion(D(fake), fake_lbl)
            opt_d.zero_grad()
            loss_d.backward()
            opt_d.step()

            z = torch.randn(cur_bs, NOISE_DIM, device=device)
            fake = G(z)
            loss_g = criterion(D(fake), real_lbl)
            opt_g.zero_grad()
            loss_g.backward()
            opt_g.step()

    G.eval()
    return G


def train_class_conditional_generators(real_embs: torch.Tensor, real_lbls: np.ndarray, seed: int, device, gan_epochs: int = GAN_EPOCHS):
    """Train one generator G_c per class c in {0, 1, 2} on training embeddings only."""
    gens = {}
    for c in range(NUM_LABELS):
        mask = real_lbls == c
        gens[c] = _train_single_gan(real_embs[mask], seed=seed + c, device=device, gan_epochs=gan_epochs)
    return gens


def sample_class_conditional(gens: dict, real_lbls: np.ndarray, n_total: int, seed: int, device):
    """Sample n_total synthetic embeddings proportionally across classes so sum == n_total."""
    set_seed(seed)
    class_counts = np.bincount(real_lbls, minlength=NUM_LABELS)
    class_fracs = class_counts / class_counts.sum()
    per_class = {c: max(1, int(round(n_total * class_fracs[c]))) for c in range(NUM_LABELS)}
    diff = n_total - sum(per_class.values())
    per_class[int(np.argmax(class_counts))] += diff

    embs_list, lbls_list = [], []
    with torch.no_grad():
        for c in range(NUM_LABELS):
            n_c = per_class[c]
            z = torch.randn(n_c, NOISE_DIM, device=device)
            embs_list.append(gens[c](z).cpu())
            lbls_list.append(torch.full((n_c,), c, dtype=torch.long))
    return torch.cat(embs_list, dim=0), torch.cat(lbls_list, dim=0), per_class


def train_unconditional_and_sample(real_embs: torch.Tensor, n_total: int, seed: int, device, gan_epochs: int = GAN_EPOCHS):
    """Train a single unconditional GAN and assign random labels (Table 9 control)."""
    G = _train_single_gan(real_embs, seed=seed, device=device, gan_epochs=gan_epochs)
    set_seed(seed)
    with torch.no_grad():
        z = torch.randn(n_total, NOISE_DIM, device=device)
        synth_emb = G(z).cpu()
    synth_lbl = torch.randint(0, NUM_LABELS, (n_total,), dtype=torch.long)
    del G
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return synth_emb, synth_lbl


def compute_metrics(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1, 2]),
    }


def evaluate_e2e_split(model, ids, masks, labels, device, batch_size: int = BATCH_SIZE):
    model.eval()
    loader = DataLoader(TensorDataset(ids, masks, labels), batch_size=batch_size, shuffle=False)
    preds, trues = [], []
    with torch.no_grad():
        for b_ids, b_masks, b_lbls in loader:
            logits = model(b_ids.to(device), attention_mask=b_masks.to(device)).logits
            preds.extend(logits.argmax(dim=-1).cpu().tolist())
            trues.extend(b_lbls.tolist())
    return compute_metrics(trues, preds), np.array(preds, dtype=int)


LABEL_NAMES = {0: "Negative", 1: "Neutral", 2: "Positive"}
NAME_TO_ID = {"Negative": 0, "Neutral": 1, "Positive": 2}
# yiyanghkust/finbert-tone pretrained id2label is {0: Neutral, 1: Positive, 2: Negative}.
# Reindexing rows [2, 0, 1] aligns its pretrained classifier head to {0: Negative, 1: Neutral, 2: Positive}.
FINBERT_TONE_TO_DATASET_PERM = [2, 0, 1]


def load_aligned_finbert_classifier(model_name: str = BASE_MODEL, align_head: bool = True):
    model = BertForSequenceClassification.from_pretrained(
        model_name, num_labels=NUM_LABELS, local_files_only=_LOCAL_ONLY
    )
    if align_head and "finbert-tone" in model_name:
        with torch.no_grad():
            model.classifier.weight.copy_(model.classifier.weight[FINBERT_TONE_TO_DATASET_PERM].clone())
            model.classifier.bias.copy_(model.classifier.bias[FINBERT_TONE_TO_DATASET_PERM].clone())
    model.config.id2label = dict(LABEL_NAMES)
    model.config.label2id = dict(NAME_TO_ID)
    return model


def finetune_e2e_with_fixed_latent(
    tr_ids, tr_masks, tr_labels,
    val_ids, val_masks, val_labels,
    te_ids, te_masks, te_labels,
    seed: int,
    device,
    extra_embeddings=None,
    extra_labels=None,
    model_name: str = BASE_MODEL,
    epochs: int = EPOCHS,
    lr: float = LR,
    synth_head_lr: float = None,
    batch_size: int = BATCH_SIZE,
    align_head: bool = True,
):
    """
    Paradigm B (matched to Algorithm 1 Stage 2 for end-to-end transformer fine-tuning):
      Uses isolated PyTorch RNG generators for real_loader vs. synth_loader (via fork_rng)
      so real-data batch order and BERT dropout masks are 100% invariant across FinBERT-only,
      RandomAug, and FinnyGAN runs.
      Each epoch:
        1. Update all transformer layers + linear head end-to-end on real tokenized batches.
        2. If extra_embeddings are provided, pass fixed synthetic vectors directly through
           model.dropout(s_emb) -> model.classifier (updating ONLY the linear head; encoder
           receives zero gradients from synthetic vectors and synthetic vectors remain fixed).
    """
    set_seed(seed)
    model = load_aligned_finbert_classifier(model_name, align_head=align_head).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    head_opt = None
    if synth_head_lr is not None:
        head_opt = torch.optim.AdamW(model.classifier.parameters(), lr=synth_head_lr)

    real_gen = torch.Generator()
    real_gen.manual_seed(seed)
    real_loader = DataLoader(
        TensorDataset(tr_ids, tr_masks, tr_labels),
        batch_size=batch_size,
        shuffle=True,
        generator=real_gen,
    )

    synth_ds = None
    if extra_embeddings is not None and extra_labels is not None and len(extra_embeddings) > 0:
        synth_ds = TensorDataset(extra_embeddings, extra_labels)

    loss_fn = nn.CrossEntropyLoss()
    fork_devices = [device] if device.type == "cuda" else []
    for epoch in range(epochs):
        model.train()
        for b_ids, b_masks, b_lbls in real_loader:
            b_ids, b_masks, b_lbls = b_ids.to(device), b_masks.to(device), b_lbls.to(device)
            outputs = model(b_ids, attention_mask=b_masks, labels=b_lbls)
            optimizer.zero_grad()
            outputs.loss.backward()
            optimizer.step()

        if synth_ds is not None:
            with torch.random.fork_rng(devices=fork_devices):
                synth_seed = seed + 5000 + epoch
                torch.manual_seed(synth_seed)
                if device.type == "cuda":
                    torch.cuda.manual_seed_all(synth_seed)
                s_gen = torch.Generator()
                s_gen.manual_seed(synth_seed)
                synth_loader = DataLoader(synth_ds, batch_size=batch_size, shuffle=True, generator=s_gen)
                opt_s = head_opt if head_opt is not None else optimizer
                for s_emb, s_lbl in synth_loader:
                    s_emb, s_lbl = s_emb.to(device), s_lbl.to(device)
                    logits = model.classifier(model.dropout(s_emb))
                    loss = loss_fn(logits, s_lbl)
                    opt_s.zero_grad()
                    loss.backward()
                    opt_s.step()

    val_metrics, val_preds = evaluate_e2e_split(model, val_ids, val_masks, val_labels, device, batch_size)
    te_metrics, te_preds = evaluate_e2e_split(model, te_ids, te_masks, te_labels, device, batch_size)

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return val_metrics, te_metrics, val_preds, te_preds


def train_eval_frozen_mlp(
    train_embs: torch.Tensor,
    train_lbls: torch.Tensor,
    val_embs: torch.Tensor,
    val_lbls: np.ndarray,
    te_embs: torch.Tensor,
    te_lbls: np.ndarray,
    seed: int,
    device,
    epochs: int = EPOCHS,
    lr: float = LR,
    batch_size: int = BATCH_SIZE,
    weight_decay: float = 0.01,
):
    """Paradigm A: Frozen FinBERT [CLS] embeddings + 2-layer MLP head (768 -> 256 -> 3)."""
    set_seed(seed)
    gen = torch.Generator()
    gen.manual_seed(seed)
    loader = DataLoader(
        TensorDataset(train_embs.float(), train_lbls.long()),
        batch_size=batch_size,
        shuffle=True,
        generator=gen,
    )
    clf = FrozenMLPClassifier(EMBED_DIM, NUM_LABELS).to(device)
    opt = torch.optim.AdamW(clf.parameters(), lr=lr, weight_decay=weight_decay)
    crit = nn.CrossEntropyLoss()

    clf.train()
    for _ in range(epochs):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = crit(clf(xb), yb)
            loss.backward()
            opt.step()

    clf.eval()
    with torch.no_grad():
        val_preds = clf(val_embs.float().to(device)).argmax(dim=-1).cpu().numpy()
        te_preds = clf(te_embs.float().to(device)).argmax(dim=-1).cpu().numpy()

    val_m = compute_metrics(val_lbls, val_preds)
    te_m = compute_metrics(te_lbls, te_preds)
    del clf
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return val_m, te_m, val_preds, te_preds
