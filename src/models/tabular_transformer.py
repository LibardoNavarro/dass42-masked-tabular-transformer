"""Tabular Transformer para encuestas DASS-42 incompletas (Integrante 3).

Idea central: cada pregunta de la encuesta es una ficha (token). El codificador
(encoder) usa autoatención para que la representación de un ítem oculto se
construya a partir de los ítems observados y, opcionalmente, de las variables
auxiliares (TIPI y demografía). La salida es, para cada uno de los 42 ítems, una
distribución sobre las 4 respuestas posibles (0..3).

Componentes:
  - Tokenizador: embedding de identidad de la ficha + embedding de su valor.
    Las respuestas ocultas usan el valor `[MASK] = 4` (contrato del Integrante 1).
  - Codificador Pre-Norm (normalización -> atención -> residual), escrito de forma
    explícita para poder devolver los pesos de atención por capa y por cabeza.
  - Cabeza por ítem: una capa lineal distinta para cada pregunta (4 logits).

No hay codificación posicional secuencial: las columnas de una tabla no tienen
orden. La variante declarada `use_position=True` añade un embedding con la
posición real de presentación (`Q#I`) solo para los ítems observados.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..constants import DEP_IDX, ANX_IDX, STR_IDX, DEMO_CAT_COLS
from ..features import (
    N_ITEMS,
    N_CLASSES,
    MASK_TOKEN,
    N_TIPI,
    N_DEMO_CAT,
    N_DEMO_NUM,
    TIPI_VOCAB,
    DEMO_CAT_VOCAB,
)


@dataclass
class TransformerConfig:
    """Hiperparámetros de arquitectura del Tabular Transformer."""

    d_model: int = 64          # dimensión de cada ficha
    n_layers: int = 3          # número de bloques del codificador
    n_heads: int = 4           # cabezas de atención por bloque
    ff_mult: int = 2           # ancho de la red feed-forward = ff_mult * d_model
    dropout: float = 0.1       # dropout en embeddings, atención y feed-forward
    use_aux: bool = True       # True: 42 DASS + 10 TIPI + 7 demografía; False: solo 42 DASS
    use_position: bool = False # variante declarada: posición Q#I de los ítems observados

    def to_dict(self) -> Dict:
        return asdict(self)

    @property
    def n_tokens(self) -> int:
        return N_ITEMS + (N_TIPI + N_DEMO_CAT + N_DEMO_NUM if self.use_aux else 0)


class MultiHeadSelfAttention(nn.Module):
    """Autoatención multi-cabeza con Q, K, V explícitos (Sesión 5 del curso)."""

    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        assert d_model % n_heads == 0, "d_model debe ser divisible por n_heads"
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        b, t, d = x.shape
        # (B, T, d) -> (B, H, T, d_head)
        q = self.q_proj(x).view(b, t, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.n_heads, self.d_head).transpose(1, 2)
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.d_head)   # (B, H, T, T)
        attn = scores.softmax(dim=-1)                                # cada fila suma 1
        out = self.attn_drop(attn) @ v                               # (B, H, T, d_head)
        out = out.transpose(1, 2).reshape(b, t, d)
        return self.out_proj(out), attn


class EncoderBlock(nn.Module):
    """Bloque Pre-Norm: x + Atención(Norm(x)); luego x + FF(Norm(x))."""

    def __init__(self, d_model: int, n_heads: int, ff_mult: int, dropout: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadSelfAttention(d_model, n_heads, dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, ff_mult * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_mult * d_model, d_model),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        a, attn = self.attn(self.norm1(x))
        x = x + self.drop(a)
        x = x + self.drop(self.ff(self.norm2(x)))
        return x, attn


class TabularTransformer(nn.Module):
    """Codificador de fichas tabulares con cabeza de reconstrucción por ítem.

    Entrada (`batch`, diccionario de tensores):
      qa_in            (B, 42) long   respuestas 0..3 y 4 = [MASK] en los ítems ocultos
      tipi             (B, 10) long   0 = faltante            (solo si use_aux)
      demo_cat         (B, 5)  long   0 = faltante            (solo si use_aux)
      demo_num         (B, 2)  float  estandarizado           (solo si use_aux)
      demo_num_missing (B, 2)  bool                            (solo si use_aux)
      qi               (B, 42) long   posición 1..42          (solo si use_position)

    Salida: logits (B, 42, 4). Con `return_attn=True` devuelve además una lista
    con la atención de cada capa, de forma (B, n_heads, n_tokens, n_tokens).
    El orden de las fichas es: 42 DASS, 10 TIPI, 5 categóricas, 2 numéricas.
    """

    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.config = config
        d = config.d_model

        # Identidad de cada ficha (qué columna es) y valor de los ítems DASS.
        self.token_id_emb = nn.Parameter(torch.zeros(config.n_tokens, d))
        # Tabla de valores propia de cada ítem DASS: 5 filas (0..3 y [MASK]) por ítem.
        self.qa_value_emb = nn.Embedding(N_ITEMS * (N_CLASSES + 1), d)
        self.register_buffer(
            "qa_offsets", torch.arange(N_ITEMS) * (N_CLASSES + 1), persistent=False
        )

        if config.use_aux:
            self.tipi_value_emb = nn.Embedding(N_TIPI * TIPI_VOCAB, d)
            self.register_buffer("tipi_offsets", torch.arange(N_TIPI) * TIPI_VOCAB, persistent=False)
            cat_sizes = [DEMO_CAT_VOCAB[c] for c in DEMO_CAT_COLS]
            offsets = [0]
            for s in cat_sizes[:-1]:
                offsets.append(offsets[-1] + s)
            self.cat_value_emb = nn.Embedding(sum(cat_sizes), d)
            self.register_buffer("cat_offsets", torch.tensor(offsets), persistent=False)
            # Variables numéricas: proyección lineal por variable y vector de "faltante".
            self.num_weight = nn.Parameter(torch.zeros(N_DEMO_NUM, d))
            self.num_missing_emb = nn.Parameter(torch.zeros(N_DEMO_NUM, d))

        if config.use_position:
            # Índice 0 = posición desconocida (ítem oculto); 1..42 = posición observada.
            self.pos_emb = nn.Embedding(N_ITEMS + 1, d)

        self.emb_drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(
            [EncoderBlock(d, config.n_heads, config.ff_mult, config.dropout) for _ in range(config.n_layers)]
        )
        self.final_norm = nn.LayerNorm(d)

        # Cabeza por ítem: una capa lineal distinta para cada una de las 42 preguntas.
        self.head_weight = nn.Parameter(torch.zeros(N_ITEMS, d, N_CLASSES))
        self.head_bias = nn.Parameter(torch.zeros(N_ITEMS, N_CLASSES))

        self._init_parameters()

    def _init_parameters(self) -> None:
        """Embeddings ~ N(0, 0.02); capas `nn.Linear` con Glorot (Sesión 1 del curso).

        La cabeza por ítem no es un conjunto de `nn.Linear`: es un único tensor
        `head_weight` de forma (42, d, 4) al que se aplica `xavier_uniform_`
        completo. PyTorch calcula entonces fan_in = 4·d y fan_out = 42·4, de modo
        que la cota es sqrt(6 / (4·d + 168)), más pequeña que la de Glorot para
        una capa lineal d -> 4 independiente, sqrt(6 / (d + 4)). Se conserva así
        porque cambiarla alteraría los resultados de las corridas ya entrenadas.
        """
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, std=0.02)
        nn.init.normal_(self.token_id_emb, std=0.02)
        nn.init.xavier_uniform_(self.head_weight)
        if self.config.use_aux:
            nn.init.normal_(self.num_weight, std=0.02)
            nn.init.normal_(self.num_missing_emb, std=0.02)

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def tokenize(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Convierte un lote en la secuencia de fichas (B, n_tokens, d_model)."""
        qa_in = batch["qa_in"]
        tokens = self.qa_value_emb(qa_in + self.qa_offsets)                    # (B, 42, d)

        if self.config.use_position:
            observed = qa_in != MASK_TOKEN
            pos_index = torch.where(observed, batch["qi"], torch.zeros_like(batch["qi"]))
            tokens = tokens + self.pos_emb(pos_index)

        if self.config.use_aux:
            tipi = self.tipi_value_emb(batch["tipi"] + self.tipi_offsets)      # (B, 10, d)
            cat = self.cat_value_emb(batch["demo_cat"] + self.cat_offsets)     # (B, 5, d)
            num = batch["demo_num"].unsqueeze(-1) * self.num_weight            # (B, 2, d)
            missing = batch["demo_num_missing"].unsqueeze(-1)
            num = torch.where(missing, self.num_missing_emb.expand_as(num), num)
            tokens = torch.cat([tokens, tipi, cat, num], dim=1)                # (B, 59, d)

        return self.emb_drop(tokens + self.token_id_emb)

    def encode(self, batch: Dict[str, torch.Tensor], return_attn: bool = False):
        """Devuelve las representaciones finales (B, n_tokens, d_model)."""
        x = self.tokenize(batch)
        attns: List[torch.Tensor] = []
        for block in self.blocks:
            x, attn = block(x)
            if return_attn:
                attns.append(attn)
        x = self.final_norm(x)
        return (x, attns) if return_attn else x

    def forward(self, batch: Dict[str, torch.Tensor], return_attn: bool = False):
        encoded = self.encode(batch, return_attn=return_attn)
        h = encoded[0] if return_attn else encoded
        # Cabeza por ítem sobre las 42 primeras fichas (los ítems DASS).
        logits = torch.einsum("bjd,jdc->bjc", h[:, :N_ITEMS], self.head_weight) + self.head_bias
        return (logits, encoded[1]) if return_attn else logits


# --------------------------------------------------------------------------- #
# Funciones de salida, puntaje y pérdida (reutilizables por la Fase 2)
# --------------------------------------------------------------------------- #

def expected_items(logits: torch.Tensor) -> torch.Tensor:
    """Valor esperado E[q] en [0, 3] de cada ítem a partir de sus 4 logits."""
    values = torch.arange(N_CLASSES, device=logits.device, dtype=logits.dtype)
    return (logits.softmax(dim=-1) * values).sum(dim=-1)


def assemble_scores(qa_true: torch.Tensor, qa_expected: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Versión diferenciable de `reconstruct_subscale_scores` (N, 3) en [0, 42].

    Conserva las respuestas observadas (`mask == False`) y usa el valor esperado
    solo en las ocultas (`mask == True`). Orden: [depresión, ansiedad, estrés].
    """
    combined = torch.where(mask, qa_expected, qa_true.to(qa_expected.dtype))
    return torch.stack(
        [combined[:, DEP_IDX].sum(dim=1), combined[:, ANX_IDX].sum(dim=1), combined[:, STR_IDX].sum(dim=1)],
        dim=1,
    )


def masked_reconstruction_loss(
    logits: torch.Tensor,
    qa_true: torch.Tensor,
    mask: torch.Tensor,
    ordinal_lambda: float = 0.0,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Pérdida de la Fase 1: entropía cruzada SOLO en las celdas ocultas.

    Con `ordinal_lambda > 0` se añade `lambda * |E[q] - q|` en esas mismas celdas,
    que penaliza más los errores lejanos en la escala ordinal 0..3.
    """
    logits_m = logits[mask]            # (n_ocultas, 4)
    target_m = qa_true[mask]           # (n_ocultas,)
    ce = F.cross_entropy(logits_m, target_m)
    parts = {"ce": ce.detach()}
    loss = ce
    if ordinal_lambda > 0:
        ordinal = (expected_items(logits_m) - target_m.to(logits_m.dtype)).abs().mean()
        parts["ordinal"] = ordinal.detach()
        loss = loss + ordinal_lambda * ordinal
    return loss, parts
