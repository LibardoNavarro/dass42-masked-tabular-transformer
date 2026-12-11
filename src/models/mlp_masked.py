"""Baseline MLP con vector de máscara binaria (`[x, mask]`) (Integrante 4).

Recibe exactamente las mismas variables que el Tabular Transformer (`src/features.py`)
concatenadas con el vector binario de máscara (`mask = (qa_in == MASK_TOKEN)`),
sin mecanismo de autoatención, y produce `(B, 42, 4)` logits para reutilizar
`expected_items`, `assemble_scores`, `masked_reconstruction_loss` y `evaluate_scenarios`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..constants import DEMO_CAT_COLS
from ..features import (
    DEMO_CAT_VOCAB,
    MASK_TOKEN,
    N_CLASSES,
    N_DEMO_NUM,
    N_ITEMS,
    N_TIPI,
    TIPI_VOCAB,
)


@dataclass
class MLPConfig:
    """Hiperparámetros de arquitectura del Baseline MLP con máscara."""

    hidden_dims: tuple[int, ...] = (256, 256, 128)
    dropout: float = 0.2
    use_aux: bool = True

    def to_dict(self) -> Dict:
        d = asdict(self)
        d["hidden_dims"] = list(self.hidden_dims)
        return d


class MaskedMLP(nn.Module):
    """Perceptrón Multicapa tabulado sobre `[x, mask]` con cabeza por ítem."""

    def __init__(self, config: MLPConfig):
        super().__init__()
        self.config = config

        # 42 ítems DASS en one-hot sobre {0, 1, 2, 3, [MASK]=4} + 42 flags binarios de máscara
        in_dim = N_ITEMS * (N_CLASSES + 1) + N_ITEMS

        if config.use_aux:
            cat_dim = sum(DEMO_CAT_VOCAB[c] for c in DEMO_CAT_COLS)
            in_dim += (N_TIPI * TIPI_VOCAB) + cat_dim + (2 * N_DEMO_NUM)

        self.in_dim = in_dim

        layers: List[nn.Module] = []
        prev_dim = in_dim
        for h_dim in config.hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(nn.LayerNorm(h_dim))
            layers.append(nn.GELU())
            layers.append(nn.Dropout(config.dropout))
            prev_dim = h_dim

        self.backbone = nn.Sequential(*layers)
        self.head = nn.Linear(prev_dim, N_ITEMS * N_CLASSES)
        self._init_parameters()

    def _init_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def build_flat_input(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Construye el vector `[x, mask]` de forma `(B, in_dim)`."""
        qa_in = batch["qa_in"]  # (B, 42) en 0..4
        qa_oh = F.one_hot(qa_in, num_classes=N_CLASSES + 1).reshape(qa_in.size(0), -1).float()
        mask_vec = (qa_in == MASK_TOKEN).float()  # (B, 42), 1.0 = oculto

        parts = [qa_oh, mask_vec]

        if self.config.use_aux:
            tipi_oh = F.one_hot(batch["tipi"], num_classes=TIPI_VOCAB).reshape(qa_in.size(0), -1).float()
            parts.append(tipi_oh)

            for j, col_name in enumerate(DEMO_CAT_COLS):
                vocab = DEMO_CAT_VOCAB[col_name]
                cat_j = F.one_hot(batch["demo_cat"][:, j], num_classes=vocab).float()
                parts.append(cat_j)

            parts.append(batch["demo_num"].float())
            parts.append(batch["demo_num_missing"].float())

        return torch.cat(parts, dim=1)

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        x = self.build_flat_input(batch)
        h = self.backbone(x)
        logits = self.head(h).view(x.size(0), N_ITEMS, N_CLASSES)
        return logits