"""Adapted PyTorch SizeFitNet (SFNet) architecture for CPU-compatible fit prediction.

MIT License
Copyright (c) 2020 Hareesh Bahuleyan
Source: https://github.com/HareeshBahuleyan/size-fit-net
Original paper: Sheikh et al., "A Deep Learning System for Predicting Size and Fit
in Fashion E-Commerce", RecSys 2019 (https://arxiv.org/pdf/1907.09844.pdf).

Key adaptations from the reference repository:
- PyTorch 2.x compatible (removed deprecated torch.autograd.Variable).
- Leakage-free features (excludes post-purchase quality rating).
- Explicit <UNK> embedding index (0) with user/item ID dropout for unseen cold-start entities.
- Optional LayerNorm inside SkipBlock, class-weighted CrossEntropyLoss, ReduceLROnPlateau,
  and early stopping on validation macro F1.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset


class SkipBlock(nn.Module):
    """Residual feed-forward block adapted from HareeshBahuleyan/size-fit-net (MIT)."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        activation: str = "relu",
        use_layer_norm: bool = True,
    ) -> None:
        super().__init__()
        if activation == "relu":
            self.activation = F.relu
        elif activation == "tanh":
            self.activation = torch.tanh
        else:
            raise ValueError(f"Unsupported activation: {activation!r}. Use 'relu' or 'tanh'.")

        self.inp_transform = nn.Linear(input_dim, output_dim)
        self.out_transform = nn.Linear(output_dim, output_dim)
        self.inp_projection = nn.Linear(input_dim, output_dim)
        self.norm1 = nn.LayerNorm(output_dim) if use_layer_norm else nn.Identity()
        self.norm2 = nn.LayerNorm(output_dim) if use_layer_norm else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.activation(self.norm1(self.inp_transform(x)))
        z = self.activation(self.norm2(self.out_transform(y) + self.inp_projection(x)))
        return z


class SFNet(nn.Module):
    """Two-pathway SizeFitNet with [u, v, |u-v|, u*v] merge (MIT, adapted from HareeshBahuleyan)."""

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        self.config = copy.deepcopy(config)
        self.embedding_dim = int(config["embedding_dim"])
        activation = config.get("activation", "relu")
        dropout = float(config.get("dropout", 0.3))
        use_layer_norm = bool(config.get("use_layer_norm", True))

        self.user_embedding = nn.Embedding(
            num_embeddings=int(config["num_user_emb"]),
            embedding_dim=self.embedding_dim,
            padding_idx=0,
            max_norm=1.0,
        )
        self.cup_size_embedding = nn.Embedding(
            num_embeddings=int(config["num_cup_size_emb"]),
            embedding_dim=self.embedding_dim,
            padding_idx=0,
            max_norm=1.0,
        )
        self.item_embedding = nn.Embedding(
            num_embeddings=int(config["num_item_emb"]),
            embedding_dim=self.embedding_dim,
            padding_idx=0,
            max_norm=1.0,
        )
        self.category_embedding = nn.Embedding(
            num_embeddings=int(config["num_category_emb"]),
            embedding_dim=self.embedding_dim,
            padding_idx=0,
            max_norm=1.0,
        )

        # User pathway
        user_dims = [2 * self.embedding_dim + int(config["num_user_numeric"])] + list(config["user_pathway"])
        user_blocks: list[nn.Module] = []
        for i in range(1, len(user_dims)):
            user_blocks.append(SkipBlock(user_dims[i - 1], user_dims[i], activation, use_layer_norm))
            user_blocks.append(nn.Dropout(p=dropout))
        self.user_transform_blocks = nn.Sequential(*user_blocks)

        # Item pathway
        item_dims = [2 * self.embedding_dim + int(config["num_item_numeric"])] + list(config["item_pathway"])
        item_blocks: list[nn.Module] = []
        for i in range(1, len(item_dims)):
            item_blocks.append(SkipBlock(item_dims[i - 1], item_dims[i], activation, use_layer_norm))
            item_blocks.append(nn.Dropout(p=dropout))
        self.item_transform_blocks = nn.Sequential(*item_blocks)

        if user_dims[-1] != item_dims[-1]:
            raise ValueError("SFNet requires user_pathway[-1] == item_pathway[-1] for merge_representations.")

        combined_dims = [4 * user_dims[-1]] + list(config["combined_pathway"])
        combined_blocks: list[nn.Module] = []
        for i in range(1, len(combined_dims)):
            combined_blocks.append(SkipBlock(combined_dims[i - 1], combined_dims[i], activation, use_layer_norm))
            combined_blocks.append(nn.Dropout(p=dropout))
        self.combined_blocks = nn.Sequential(*combined_blocks)

        self.hidden2output = nn.Linear(combined_dims[-1], int(config.get("num_targets", 3)))

    @staticmethod
    def merge_representations(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return torch.cat([u, v, torch.abs(u - v), u * v], dim=-1)

    def forward(self, batch_input: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        user_emb = self.user_embedding(batch_input["user_id"])
        cup_emb = self.cup_size_embedding(batch_input["cup_size"])
        u_in = torch.cat([user_emb, cup_emb, batch_input["user_numeric"]], dim=-1)
        u = self.user_transform_blocks(u_in)

        item_emb = self.item_embedding(batch_input["item_id"])
        cat_emb = self.category_embedding(batch_input["category"])
        v_in = torch.cat([item_emb, cat_emb, batch_input["item_numeric"]], dim=-1)
        v = self.item_transform_blocks(v_in)

        combined = self.merge_representations(u, v)
        combined = self.combined_blocks(combined)
        logits = self.hidden2output(combined)
        pred_probs = F.softmax(logits, dim=-1)
        return logits, pred_probs


class FitTensorDataset(Dataset):
    def __init__(
        self,
        user_id: np.ndarray,
        cup_size: np.ndarray,
        user_numeric: np.ndarray,
        item_id: np.ndarray,
        category: np.ndarray,
        item_numeric: np.ndarray,
        fit_label: np.ndarray | None = None,
    ) -> None:
        self.user_id = torch.as_tensor(user_id, dtype=torch.long)
        self.cup_size = torch.as_tensor(cup_size, dtype=torch.long)
        self.user_numeric = torch.as_tensor(user_numeric, dtype=torch.float32)
        self.item_id = torch.as_tensor(item_id, dtype=torch.long)
        self.category = torch.as_tensor(category, dtype=torch.long)
        self.item_numeric = torch.as_tensor(item_numeric, dtype=torch.float32)
        self.fit_label = None if fit_label is None else torch.as_tensor(fit_label, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.user_id)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = {
            "user_id": self.user_id[idx],
            "cup_size": self.cup_size[idx],
            "user_numeric": self.user_numeric[idx],
            "item_id": self.item_id[idx],
            "category": self.category[idx],
            "item_numeric": self.item_numeric[idx],
        }
        if self.fit_label is not None:
            item["fit"] = self.fit_label[idx]
        return item


@dataclass
class SFNetTrainConfig:
    embedding_dim: int = 12
    user_pathway: list[int] = field(default_factory=lambda: [128, 64])
    item_pathway: list[int] = field(default_factory=lambda: [128, 64])
    combined_pathway: list[int] = field(default_factory=lambda: [128, 64, 32])
    activation: str = "relu"
    dropout: float = 0.30
    use_layer_norm: bool = True
    user_id_dropout: float = 0.30
    item_id_dropout: float = 0.10
    batch_size: int = 512
    max_epochs: int = 10
    patience: int = 3
    lr: float = 1e-3
    weight_decay: float = 1e-4
    use_class_weights: bool = True
    seed: int = 42


def train_sfnet(
    train_ds: FitTensorDataset,
    val_ds: FitTensorDataset,
    model_config: dict[str, Any],
    train_cfg: SFNetTrainConfig,
) -> tuple[SFNet, list[dict[str, float]]]:
    """Train SFNet on CPU with early stopping on validation macro F1."""
    torch.manual_seed(train_cfg.seed)
    np.random.seed(train_cfg.seed)

    device = torch.device("cpu")
    model = SFNet(model_config).to(device)

    class_weights = None
    if train_cfg.use_class_weights and train_ds.fit_label is not None:
        labels_np = train_ds.fit_label.numpy()
        counts = np.bincount(labels_np, minlength=int(model_config.get("num_targets", 3))).astype(np.float32)
        counts = np.maximum(counts, 1.0)
        weights = counts.sum() / (len(counts) * counts)
        class_weights = torch.tensor(weights, dtype=torch.float32, device=device)

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=train_cfg.lr, weight_decay=train_cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=1)

    train_loader = DataLoader(train_ds, batch_size=train_cfg.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=1024, shuffle=False)

    best_f1 = -1.0
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0
    history: list[dict[str, float]] = []

    for epoch in range(1, train_cfg.max_epochs + 1):
        model.train()
        total_loss = 0.0
        n_samples = 0
        for batch in train_loader:
            if train_cfg.user_id_dropout > 0:
                mask = torch.rand_like(batch["user_id"].float()) < train_cfg.user_id_dropout
                batch["user_id"] = batch["user_id"].masked_fill(mask, 0)
            if train_cfg.item_id_dropout > 0:
                mask = torch.rand_like(batch["item_id"].float()) < train_cfg.item_id_dropout
                batch["item_id"] = batch["item_id"].masked_fill(mask, 0)

            optimizer.zero_grad()
            logits, _ = model(batch)
            loss = criterion(logits, batch["fit"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            bs = batch["fit"].size(0)
            total_loss += float(loss.item()) * bs
            n_samples += bs

        train_loss = total_loss / max(n_samples, 1)

        # Evaluate on validation set (all batches, fixing reference repo's [:-1] bug!)
        model.eval()
        val_losses: list[float] = []
        val_targets: list[np.ndarray] = []
        val_preds: list[np.ndarray] = []
        with torch.no_grad():
            for batch in val_loader:
                logits, probs = model(batch)
                vloss = criterion(logits, batch["fit"])
                val_losses.append(float(vloss.item()) * batch["fit"].size(0))
                val_targets.append(batch["fit"].numpy())
                val_preds.append(probs.numpy())

        y_true = np.concatenate(val_targets)
        y_prob = np.concatenate(val_preds, axis=0)
        val_loss = float(sum(val_losses) / max(len(y_true), 1))
        val_macro_f1 = float(f1_score(y_true, y_prob.argmax(axis=-1), average="macro"))

        scheduler.step(val_macro_f1)
        history.append(
            {
                "epoch": float(epoch),
                "train_loss": round(train_loss, 5),
                "val_loss": round(val_loss, 5),
                "val_macro_f1": round(val_macro_f1, 5),
                "lr": float(optimizer.param_groups[0]["lr"]),
            }
        )
        print(
            f"[SFNet] Epoch {epoch:02d}/{train_cfg.max_epochs} | "
            f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} val_macro_f1={val_macro_f1:.4f}"
        )

        if val_macro_f1 > best_f1 + 1e-4:
            best_f1 = val_macro_f1
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= train_cfg.patience:
                print(f"[SFNet] Early stopping at epoch {epoch} (best val_macro_f1={best_f1:.4f})")
                break

    model.load_state_dict(best_state)
    model.eval()
    return model, history


def predict_sfnet_proba(model: SFNet, ds: FitTensorDataset, batch_size: int = 1024) -> np.ndarray:
    model.eval()
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    preds: list[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            _, probs = model(batch)
            preds.append(probs.numpy())
    return np.concatenate(preds, axis=0)
