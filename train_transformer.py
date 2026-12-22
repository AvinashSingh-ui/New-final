"""
train_transformer.py
--------------------
Step 3 of the Medical Gesture Recognition pipeline.

Loads the .npy keypoint sequences produced by extract_keypoints.py and trains
a Transformer-based sequence classifier to recognise medical gestures.

Architecture overview:
    Input  : (batch, seq_len, 258)  — padded/truncated keypoint sequences
    LayerNorm : per-sequence feature normalisation
    Linear : 258 → 192              — project to model dimension
    + CLS token prepended
    + Sinusoidal positional encoding
    TransformerEncoder (3 layers, 8 heads, d_ff=768, dropout=0.3)
    CLS + mean-pool fusion → Linear(384, num_classes)

Training:
    80 / 10 / 10   train / val / test split (stratified)
    Adam optimizer, OneCycleLR scheduler
    Mixup augmentation (alpha=0.2)
    Early stopping (patience=25)
    Test-Time Augmentation (TTA) for final evaluation
    Best model saved to model.pth

Outputs:
    model.pth                — best checkpoint
    training_curves.png      — loss & accuracy curves
    class_names.txt          — ordered list of class labels

Usage:
    python train_transformer.py
    python train_transformer.py --keypoints_dir Keypoints --epochs 200
"""

import os
import math
import argparse
import random
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from gesture_data import mirror_sequence, normalize_landmarks

# ---------------------------------------------------------------------------
# Hyper-parameters / Configuration
# ---------------------------------------------------------------------------
KEYPOINT_DIM   = 258    # values per frame (must match extract_keypoints.py)
D_MODEL        = 192    # transformer hidden dimension (increased)
N_HEADS        = 8      # attention heads
N_LAYERS       = 3      # transformer encoder layers (reduced to fight overfitting)
D_FF           = 768    # feed-forward dimension
DROPOUT        = 0.3    # increased from 0.1
MAX_SEQ_LEN    = 100    # pad / truncate all sequences to this length
BATCH_SIZE     = 16
LR             = 3e-4   # peak LR for OneCycleLR
EPOCHS         = 200    # more epochs with early stopping
PATIENCE       = 25     # increased patience
WEIGHT_DECAY   = 5e-4   # stronger L2 regularisation
MIXUP_ALPHA    = 0.3    # mixup strength (0 = off)
TTA_N          = 5      # number of augmented views for test-time augmentation

# Augmentation strengths
AUG_NOISE_STD      = 0.015   # Gaussian noise on keypoints
AUG_SCALE_RANGE    = (0.85, 1.15)  # temporal scale jitter
AUG_SHIFT_FRAC     = 0.15   # max temporal shift fraction
AUG_SPATIAL_DROP_P = 0.10   # probability to zero an entire landmark channel
AUG_FLIP_P         = 0.5    # horizontal flip probability


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a Transformer classifier on gesture keypoints."
    )
    parser.add_argument(
        "--keypoints_dir", type=str, default="Keypoints",
        help="Root directory produced by extract_keypoints.py."
    )
    parser.add_argument(
        "--model_out", type=str, default="model.pth",
        help="Path to save the best model checkpoint."
    )
    parser.add_argument(
        "--epochs", type=int, default=EPOCHS,
        help="Maximum training epochs."
    )
    parser.add_argument(
        "--max_seq_len", type=int, default=MAX_SEQ_LEN,
        help="Pad / truncate sequences to this many frames."
    )
    parser.add_argument(
        "--batch_size", type=int, default=BATCH_SIZE
    )
    parser.add_argument(
        "--lr", type=float, default=LR
    )
    parser.add_argument(
        "--no_aug", action="store_true",
        help="Disable data augmentation (for ablation)."
    )
    parser.add_argument(
        "--no_tta", action="store_true",
        help="Disable test-time augmentation."
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Data Augmentation
# ---------------------------------------------------------------------------

class GestureAugmenter:
    """
    On-the-fly augmentation for keypoint sequences.
    All operations are applied on numpy arrays of shape (T, D).
    """

    def __init__(
        self,
        noise_std:      float = AUG_NOISE_STD,
        scale_range:    tuple = AUG_SCALE_RANGE,
        shift_frac:     float = AUG_SHIFT_FRAC,
        spatial_drop_p: float = AUG_SPATIAL_DROP_P,
        flip_p:         float = AUG_FLIP_P,
    ):
        self.noise_std      = noise_std
        self.scale_range    = scale_range
        self.shift_frac     = shift_frac
        self.spatial_drop_p = spatial_drop_p
        self.flip_p         = flip_p

    def __call__(self, seq: np.ndarray) -> np.ndarray:
        """seq: (T, D) float32"""
        seq = seq.copy()
        seq = self._temporal_scale(seq)
        seq = self._temporal_shift(seq)
        seq = self._add_noise(seq)
        seq = self._spatial_dropout(seq)
        seq = self._horizontal_flip(seq)
        return seq

    # ── Individual transforms ───────────────────────────────────────────────

    def _add_noise(self, seq: np.ndarray) -> np.ndarray:
        """Add zero-mean Gaussian noise only to active xyz coordinates."""
        out = seq.copy()
        num_frames = len(out)
        for xyz in (out[:, :132].reshape(num_frames, 33, 4)[:, :, :3],
                    out[:, 132:].reshape(num_frames, 42, 3)):
            active = np.any(xyz != 0, axis=2)
            if active.any():
                noise = np.random.randn(int(active.sum()), 3).astype(np.float32) * self.noise_std
                xyz[active] = xyz[active] + noise
        return out

    def _temporal_scale(self, seq: np.ndarray) -> np.ndarray:
        """Randomly stretch or compress the sequence in time then re-pad/truncate."""
        T, D = seq.shape
        scale = random.uniform(*self.scale_range)
        new_T = max(1, int(T * scale))
        # Resample via linear interpolation
        old_idx = np.linspace(0, T - 1, new_T)
        new_seq = np.zeros((new_T, D), dtype=np.float32)
        for d in range(D):
            new_seq[:, d] = np.interp(old_idx, np.arange(T), seq[:, d])
        return new_seq

    def _temporal_shift(self, seq: np.ndarray) -> np.ndarray:
        """Randomly shift the sequence forward or backward in time."""
        T = seq.shape[0]
        max_shift = max(1, int(T * self.shift_frac))
        shift = random.randint(-max_shift, max_shift)
        if shift > 0:
            seq = np.concatenate([np.zeros((shift, seq.shape[1]), dtype=np.float32), seq[:-shift]], axis=0)
        elif shift < 0:
            seq = np.concatenate([seq[-shift:], np.zeros((-shift, seq.shape[1]), dtype=np.float32)], axis=0)
        return seq

    def _spatial_dropout(self, seq: np.ndarray) -> np.ndarray:
        """Randomly zero out landmarks using correct pose (4) and hand (3) strides."""
        D = seq.shape[1]
        for start in range(0, min(132, D), 4):
            if random.random() < self.spatial_drop_p:
                seq[:, start:start + 4] = 0.0
        for start in range(132, D - 2, 3):
            if random.random() < self.spatial_drop_p:
                seq[:, start:start + 3] = 0.0
        return seq

    def _horizontal_flip(self, seq: np.ndarray) -> np.ndarray:
        """Mirror centered pose and hand landmarks with left/right swapping."""
        if random.random() < self.flip_p:
            return mirror_sequence(seq)
        return seq


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

def normalize_sequence(seq: np.ndarray) -> np.ndarray:
    """Center each frame at the shoulder midpoint, preserving static poses and visibility."""
    return np.stack([normalize_landmarks(row) for row in seq]).astype(np.float32)


class GestureDataset(Dataset):
    """Loads pre-extracted keypoint .npy files for gesture classification."""

    def __init__(
        self,
        sequences,
        labels,
        max_seq_len: int,
        augmenter: GestureAugmenter = None,
    ):
        """
        Args:
            sequences   : list of np.ndarray, each shape (T, KEYPOINT_DIM)
            labels      : list of int class indices
            max_seq_len : fixed sequence length (pad with 0 or truncate)
            augmenter   : optional GestureAugmenter (only used during training)
        """
        self.max_seq_len = max_seq_len
        self.augmenter   = augmenter
        # Store raw sequences (don't pre-process so augmentation sees originals)
        self.raw_seqs = sequences
        self.labels   = [torch.tensor(lbl, dtype=torch.long) for lbl in labels]

    def _pad_or_truncate(self, seq: np.ndarray) -> np.ndarray:
        T = seq.shape[0]
        if T >= self.max_seq_len:
            return seq[:self.max_seq_len]
        pad = np.zeros((self.max_seq_len - T, seq.shape[1]), dtype=np.float32)
        return np.concatenate([seq, pad], axis=0)

    def __len__(self):
        return len(self.raw_seqs)

    def __getitem__(self, idx):
        seq = normalize_sequence(self.raw_seqs[idx].astype(np.float32))

        # Apply augmentation after centering (so mirror flips around shoulders) and before padding.
        if self.augmenter is not None:
            seq = self.augmenter(seq)

        seq = self._pad_or_truncate(seq)
        return torch.tensor(seq, dtype=torch.float32), self.labels[idx]


# ---------------------------------------------------------------------------
# Positional Encoding
# ---------------------------------------------------------------------------

class PositionalEncoding(nn.Module):
    """Standard sinusoidal positional encoding."""

    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float)
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)                    # (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, d_model)
        x = x + self.pe[:, : x.size(1), :]
        return self.dropout(x)


# ---------------------------------------------------------------------------
# Transformer Classifier (improved)
# ---------------------------------------------------------------------------

class GestureTransformer(nn.Module):
    """
    Transformer encoder with:
      - LayerNorm on raw features before projection
      - Learnable CLS token
      - Sinusoidal positional encoding
      - Mean-pool + CLS fusion for richer representation
      - Deeper classification head
    """

    def __init__(
        self,
        input_dim:   int,
        num_classes: int,
        d_model:     int   = D_MODEL,
        n_heads:     int   = N_HEADS,
        n_layers:    int   = N_LAYERS,
        d_ff:        int   = D_FF,
        dropout:     float = DROPOUT,
        max_seq_len: int   = MAX_SEQ_LEN,
    ):
        super().__init__()

        # Normalise raw features
        self.input_norm = nn.LayerNorm(input_dim)

        # Project raw keypoints to model dimension
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
        )

        # Learnable CLS token
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        # Positional encoding (seq_len + 1 for the CLS token)
        self.pos_enc = PositionalEncoding(d_model, max_len=max_seq_len + 1, dropout=dropout)

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,   # (batch, seq, d_model)
            norm_first=True,    # Pre-LN: more stable training
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=n_layers,
            enable_nested_tensor=False,
        )

        # Classification head: CLS + mean-pool fusion
        # Concatenate CLS token output and mean of all frame tokens → 2*d_model
        self.classifier = nn.Sequential(
            nn.LayerNorm(d_model * 2),
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, input_dim)
        Returns:
            logits: (batch, num_classes)
        """
        batch = x.size(0)

        # Normalise & project
        x = self.input_norm(x)                                  # (B, T, input_dim)
        x = self.input_proj(x)                                  # (B, T, d_model)

        # Prepend CLS token
        cls = self.cls_token.expand(batch, -1, -1)              # (B, 1, d_model)
        x   = torch.cat([cls, x], dim=1)                        # (B, T+1, d_model)

        # Positional encoding
        x = self.pos_enc(x)

        # Transformer
        x = self.transformer(x)                                 # (B, T+1, d_model)

        # Dual pooling: CLS token + mean of frame tokens
        cls_out  = x[:, 0, :]                                   # (B, d_model)
        mean_out = x[:, 1:, :].mean(dim=1)                      # (B, d_model)
        fused    = torch.cat([cls_out, mean_out], dim=1)        # (B, 2*d_model)

        return self.classifier(fused)                           # (B, num_classes)


# ---------------------------------------------------------------------------
# Mixup
# ---------------------------------------------------------------------------

def mixup_data(x, y, alpha=0.3, device="cpu"):
    """
    Returns mixed inputs, pairs of targets, and lambda.
    Mixed loss = lambda * loss(pred, y_a) + (1-lambda) * loss(pred, y_b)
    """
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1.0

    batch_size = x.size(0)
    index = torch.randperm(batch_size, device=device)

    mixed_x = lam * x + (1 - lam) * x[index]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_dataset(keypoints_dir: Path):
    """
    Walk the Keypoints/ directory and load all .npy files.

    Returns:
        sequences  : list of np.ndarray [(T, 258), ...]
        raw_labels : list of str class names
    """
    sequences  = []
    raw_labels = []

    for class_dir in sorted(keypoints_dir.iterdir()):
        if not class_dir.is_dir():
            continue
        for npy_file in sorted(class_dir.glob("*.npy")):
            seq = np.load(str(npy_file))          # (T, 258)
            if seq.ndim != 2 or seq.shape[1] != KEYPOINT_DIM:
                print(f"  [WARNING] Unexpected shape {seq.shape} in {npy_file}, skipping.")
                continue
            sequences.append(seq)
            raw_labels.append(class_dir.name)

    return sequences, raw_labels


# ---------------------------------------------------------------------------
# Training helpers
# ---------------------------------------------------------------------------

def train_one_epoch(model, loader, optimizer, criterion, device, scheduler=None, mixup_alpha=0.3):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)

        # Mixup
        if mixup_alpha > 0:
            x, y_a, y_b, lam = mixup_data(x, y, alpha=mixup_alpha, device=device)
            optimizer.zero_grad()
            logits = model(x)
            loss = mixup_criterion(criterion, logits, y_a, y_b, lam)
        else:
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        # Step scheduler per batch for OneCycleLR
        if scheduler is not None:
            scheduler.step()

        total_loss += loss.item() * x.size(0)
        preds       = logits.argmax(dim=1)
        # For mixup, accuracy is approximate (based on original labels)
        if mixup_alpha > 0:
            correct += (lam * (preds == y_a).float() + (1 - lam) * (preds == y_b).float()).sum().item()
        else:
            correct += (preds == y).sum().item()
        total += x.size(0)

    if total == 0:
        return 0.0, 0.0
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for x, y in loader:
        x, y   = x.to(device), y.to(device)
        logits = model(x)
        loss   = criterion(logits, y)

        total_loss += loss.item() * x.size(0)
        preds       = logits.argmax(dim=1)
        correct    += (preds == y).sum().item()
        total      += x.size(0)

    if total == 0:
        return 0.0, 0.0
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate_tta(model, dataset, criterion, device, n_aug=TTA_N):
    """
    Test-Time Augmentation: run each sample through the model N times with
    random augmentation, average the softmax probabilities, then predict.
    """
    model.eval()
    augmenter = GestureAugmenter()  # same augmenter as training

    all_probs  = []
    all_labels = []

    for idx in range(len(dataset)):
        seq_raw = dataset.raw_seqs[idx].astype(np.float32)
        label   = dataset.labels[idx]

        probs_sum = torch.zeros(1)  # will be re-initialised on first pass

        for aug_i in range(n_aug):
            centered = normalize_sequence(seq_raw)
            seq = centered if aug_i == 0 else augmenter(centered)

            # Pad/truncate
            T, D = seq.shape
            max_len = dataset.max_seq_len
            if T >= max_len:
                seq = seq[:max_len]
            else:
                pad = np.zeros((max_len - T, D), dtype=np.float32)
                seq = np.concatenate([seq, pad], axis=0)

            x = torch.tensor(seq, dtype=torch.float32).unsqueeze(0).to(device)
            logits = model(x)                         # (1, num_classes)
            p = torch.softmax(logits, dim=1).cpu()

            if aug_i == 0:
                probs_sum = p
            else:
                probs_sum = probs_sum + p

        avg_probs = probs_sum / n_aug
        all_probs.append(avg_probs)
        all_labels.append(label.item())

    all_probs  = torch.cat(all_probs, dim=0)          # (N, num_classes)
    all_labels = torch.tensor(all_labels)             # (N,)

    preds   = all_probs.argmax(dim=1)
    correct = (preds == all_labels).sum().item()
    # Compute cross-entropy loss on averaged probabilities
    loss = F.cross_entropy(torch.log(all_probs + 1e-9), all_labels).item()

    return loss, correct / len(dataset)


def plot_curves(history: dict, save_path: str):
    """Save training/validation loss and accuracy curves."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Medical Gesture Transformer — Training Curves", fontsize=14)

    epochs = range(1, len(history["train_loss"]) + 1)

    # Loss
    axes[0].plot(epochs, history["train_loss"], label="Train Loss", linewidth=2)
    axes[0].plot(epochs, history["val_loss"],   label="Val Loss",   linewidth=2)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].set_title("Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Accuracy
    axes[1].plot(epochs, history["train_acc"], label="Train Acc", linewidth=2)
    axes[1].plot(epochs, history["val_acc"],   label="Val Acc",   linewidth=2)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title("Accuracy")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  Curves saved → {save_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    # Reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)

    keypoints_root = Path(args.keypoints_dir)
    if not keypoints_root.exists():
        print(f"[ERROR] Keypoints directory not found: {keypoints_root.resolve()}")
        print("        Please run extract_keypoints.py first.")
        return

    # ── Load data ───────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("  Medical Gesture Transformer — Training (v2 Enhanced)")
    print(f"{'='*60}")
    print("  Loading keypoints …")

    sequences, raw_labels = load_dataset(keypoints_root)
    if not sequences:
        print("[ERROR] No keypoint files found. Run extract_keypoints.py first.")
        return

    # Encode string labels → integers
    le          = LabelEncoder()
    int_labels  = le.fit_transform(raw_labels)
    num_classes = len(le.classes_)
    class_names = list(le.classes_)

    print(f"  Samples     : {len(sequences)}")
    print(f"  Classes     : {num_classes}")
    for i, name in enumerate(class_names):
        count = int_labels.tolist().count(i)
        print(f"    [{i:02d}] {name:<40}  {count} samples")

    # Save class names for inference
    with open("class_names.txt", "w") as f:
        for name in class_names:
            f.write(name + "\n")
    print("  class_names.txt saved.")

    # ── Split ────────────────────────────────────────────────────────────────
    idx = list(range(len(sequences)))

    train_idx, temp_idx, train_lbl, temp_lbl = train_test_split(
        idx, int_labels, test_size=0.2, stratify=int_labels, random_state=42
    )
    val_idx, test_idx, val_lbl, test_lbl = train_test_split(
        temp_idx, temp_lbl, test_size=0.5, stratify=temp_lbl, random_state=42
    )

    train_seqs = [sequences[i] for i in train_idx]
    val_seqs   = [sequences[i] for i in val_idx]
    test_seqs  = [sequences[i] for i in test_idx]

    print(f"\n  Train / Val / Test: {len(train_seqs)} / {len(val_seqs)} / {len(test_seqs)}")

    max_seq = args.max_seq_len

    # Augmenter only for training
    augmenter = None if args.no_aug else GestureAugmenter()

    train_ds = GestureDataset(train_seqs, train_lbl, max_seq, augmenter=augmenter)
    val_ds   = GestureDataset(val_seqs,   val_lbl,   max_seq, augmenter=None)
    test_ds  = GestureDataset(test_seqs,  test_lbl,  max_seq, augmenter=None)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,  num_workers=0, drop_last=len(train_ds) > args.batch_size)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader  = DataLoader(test_ds,  batch_size=args.batch_size, shuffle=False, num_workers=0)

    # ── Model ────────────────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n  Device: {device}")

    model = GestureTransformer(
        input_dim   = KEYPOINT_DIM,
        num_classes = num_classes,
        d_model     = D_MODEL,
        n_heads     = N_HEADS,
        n_layers    = N_LAYERS,
        d_ff        = D_FF,
        dropout     = DROPOUT,
        max_seq_len = max_seq,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Parameters: {total_params:,}")

    # Label smoothing cross-entropy
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=WEIGHT_DECAY,
        betas=(0.9, 0.999),
    )

    # OneCycleLR — steps per batch, so total steps = epochs * batches_per_epoch
    steps_per_epoch = max(1, len(train_loader))
    total_steps     = args.epochs * steps_per_epoch

    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr        = args.lr,
        total_steps   = total_steps,
        pct_start     = 0.1,        # 10% warm-up
        anneal_strategy = "cos",
        div_factor    = 25.0,       # initial_lr = max_lr / 25
        final_div_factor = 1e4,     # final_lr = initial_lr / 1e4
    )

    use_mixup = (not args.no_aug) and MIXUP_ALPHA > 0

    # ── Training loop ────────────────────────────────────────────────────────
    history      = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc = -1.0
    patience_ctr = 0

    aug_status = "ON" if augmenter else "OFF"
    print(f"  Augmentation : {aug_status}")
    print(f"  Mixup alpha  : {MIXUP_ALPHA if use_mixup else 'OFF'}")
    print(f"  TTA views    : {TTA_N if not args.no_tta else 'OFF'}")
    print(f"  Max epochs   : {args.epochs}   Early-stop patience : {PATIENCE}")
    print(f"{'='*60}")
    print(f"  {'Epoch':>6}  {'TrLoss':>8}  {'TrAcc':>8}  {'VlLoss':>8}  {'VlAcc':>8}  LR")
    print(f"  {'-'*55}")

    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = train_one_epoch(
            model, train_loader, optimizer, criterion, device,
            scheduler=scheduler,
            mixup_alpha=MIXUP_ALPHA if use_mixup else 0.0,
        )
        vl_loss, vl_acc = evaluate(model, val_loader, criterion, device)

        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["val_loss"].append(vl_loss)
        history["val_acc"].append(vl_acc)

        current_lr = optimizer.param_groups[0]["lr"]
        marker = " ✓" if vl_acc > best_val_acc else ""
        print(
            f"  {epoch:>6}  {tr_loss:>8.4f}  {tr_acc:>8.4f}  "
            f"{vl_loss:>8.4f}  {vl_acc:>8.4f}  {current_lr:.2e}{marker}"
        )

        # Save best
        if vl_acc > best_val_acc:
            best_val_acc = vl_acc
            torch.save({
                "epoch":       epoch,
                "model_state": model.state_dict(),
                "class_names": class_names,
                "num_classes": num_classes,
                "d_model":     D_MODEL,
                "n_heads":     N_HEADS,
                "n_layers":    N_LAYERS,
                "d_ff":        D_FF,
                "dropout":     DROPOUT,
                "max_seq_len": max_seq,
            }, args.model_out)
            patience_ctr = 0
        else:
            patience_ctr += 1
            if patience_ctr >= PATIENCE:
                print(f"\n  Early stopping at epoch {epoch} (patience={PATIENCE}).")
                break

    # ── Test evaluation ──────────────────────────────────────────────────────
    # Load best checkpoint for test evaluation
    ckpt = torch.load(args.model_out, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])

    # Standard evaluation
    test_loss, test_acc = evaluate(model, test_loader, criterion, device)

    # Test-Time Augmentation evaluation
    if not args.no_tta:
        tta_loss, tta_acc = evaluate_tta(model, test_ds, criterion, device, n_aug=TTA_N)
    else:
        tta_loss, tta_acc = test_loss, test_acc

    print(f"\n{'='*60}")
    print("  Final Results")
    print(f"{'='*60}")
    print(f"  Best Val Accuracy   : {best_val_acc * 100:.2f}%")
    print(f"  Test Accuracy       : {test_acc * 100:.2f}%  (no TTA)")
    print(f"  Test Accuracy (TTA) : {tta_acc * 100:.2f}%  ({TTA_N} augmented views)")
    print(f"  Test Loss           : {test_loss:.4f}")
    print(f"  Best checkpoint     : {args.model_out}")
    print(f"{'='*60}\n")

    # ── Plots ────────────────────────────────────────────────────────────────
    plot_curves(history, "training_curves.png")

    print("  ✅  Training complete!\n")
    print(f"  Train / Val / Test: {len(train_seqs)} / {len(val_seqs)} / {len(test_seqs)}")
    print("  Output files:")
    print(f"    model.pth            — best model weights")
    print(f"    class_names.txt      — ordered class labels")
    print(f"    training_curves.png  — loss & accuracy plots\n")


if __name__ == "__main__":
    main()
