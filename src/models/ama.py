"""Adaptive Multiscale Attention (AMA): Dentamaro et al., IEEE TNNLS 36(4), 2025.

Implementation of Eq.(1)-(8) and Fig.1 of the paper:

    x (f) ──► n parallel excitation branches, r_i ∈ linspace(1/n, 1, n)          Eq.(1)-(3)
              s_i = sigmoid(W2 · ELU(W1 · x)),  W1: f -> round(f·r_i),  W2: -> f
          ──► merge (add | avg | concat | hadamard) -> W_l                        Eq.(4)
                ──► LayerNorm -> ⊙ x  (= "Wlz", the layer used for explanation, Eq.10-11)
          ──► LayerNorm  (= z, "normalized attention")
                ──► TrA = z @ sigmoid(W_t),  W_t ∈ R^{f×f}, initialised to τ·I           Eq.(5)-(6)
          ──► Dense(f, ELU) -> Dense(f, ELU) -> Dense(out)                        Eq.(7)-(8)

Points where the paper is ambiguous, and the choices made here (also listed in the report):
  * Eq.(1) lost its rounding brackets in typesetting -> n = max(2, ceil(sqrt(f))).
  * merge "concat" yields n·f values, which cannot be multiplied with x (f values) -> Linear back to f.
  * merge "hadamard": Eq.(4) writes ∏ s_{i-1}*s_i -> read as the product of all s_i.
  * TrA is called a "dot product" -> matrix product z @ sigmoid(W_t), not element-wise.
  * W_t: Section III-B says 0.1·I, Section V says zeros -> parameter `tra_init` ("identity0.1" | "zeros").
  * Without excitation (ablation): z = LayerNorm(x). Without TrA: TrA = z.
"""
from __future__ import annotations

import math

import torch
from torch import nn

MERGES = ("add", "avg", "concat", "hadamard")


def n_branches(f: int) -> int:
    """Eq.(1): number of excitation branches, sublinear in the number of features."""
    return max(2, math.ceil(math.sqrt(f)))


def squeeze_ratios(n: int) -> list[float]:
    """n compression ratios, evenly spaced in [1/n, 1]."""
    return torch.linspace(1.0 / n, 1.0, n).tolist()


class Excitation(nn.Module):
    """Eq.(2): s = sigmoid(W2 · ELU(W1 · x)). He (kaiming) initialisation, as in the paper."""

    def __init__(self, f: int, r: float):
        super().__init__()
        h = max(1, round(f * r))
        self.fc1, self.fc2 = nn.Linear(f, h), nn.Linear(h, f)
        for fc in (self.fc1, self.fc2):
            nn.init.kaiming_normal_(fc.weight, nonlinearity="relu")
            nn.init.zeros_(fc.bias)

    def forward(self, x):
        return torch.sigmoid(self.fc2(nn.functional.elu(self.fc1(x))))


class AMA(nn.Module):
    def __init__(self, n_features: int, n_outputs: int, merge: str = "add",
                 tra_init: str = "identity0.1", tau: float = 0.1,
                 use_excitation: bool = True, use_tra: bool = True,
                 tra_mode: str = "matmul", ln_eps: float = 1e-5):
        super().__init__()
        if merge not in MERGES:
            raise ValueError(f"merge must be one of {MERGES}")
        f = n_features
        self.f, self.merge = f, merge
        self.use_excitation, self.use_tra = use_excitation, use_tra
        self.tra_mode = tra_mode  # "matmul" (Eq.6) | "elementwise" (alternative reading: z ⊙ sigmoid(w))
        self.n = n_branches(f)
        self.ratios = squeeze_ratios(self.n)

        if use_excitation:
            self.branches = nn.ModuleList(Excitation(f, r) for r in self.ratios)
            self.concat_proj = nn.Linear(self.n * f, f) if merge == "concat" else None
            self.ln1 = nn.LayerNorm(f, eps=ln_eps)
        self.ln2 = nn.LayerNorm(f, eps=ln_eps)

        if use_tra:
            if tra_init == "identity0.1":
                w0 = tau * torch.eye(f)
            elif tra_init == "zeros":
                w0 = torch.zeros(f, f)
            else:
                raise ValueError("tra_init must be 'identity0.1' or 'zeros'")
            if tra_mode == "elementwise":
                w0 = w0.diagonal().clone()
            elif tra_mode != "matmul":
                raise ValueError("tra_mode must be 'matmul' or 'elementwise'")
            self.W_t = nn.Parameter(w0)

        self.dense1, self.dense2 = nn.Linear(f, f), nn.Linear(f, f)
        self.head = nn.Linear(f, n_outputs)
        for fc in (self.dense1, self.dense2, self.head):  # Keras Dense default: glorot_uniform
            nn.init.xavier_uniform_(fc.weight)
            nn.init.zeros_(fc.bias)

    # ------------------------------------------------------------------ parts
    def _merge(self, S: list[torch.Tensor]) -> torch.Tensor:
        if self.merge == "add":
            return torch.stack(S).sum(0)
        if self.merge == "avg":
            return torch.stack(S).mean(0)
        if self.merge == "hadamard":
            return torch.stack(S).prod(0)
        return self.concat_proj(torch.cat(S, dim=-1))

    def attention(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return the intermediate tensors used for explanation (Section IV of the paper)."""
        out = {}
        if self.use_excitation:
            S = [b(x) for b in self.branches]
            out["S"] = torch.stack(S, dim=1)          # (batch, n, f): Eq.(3), used in Eq.(9)
            out["Wl"] = self._merge(S)                # Eq.(4)
            out["Wlz"] = self.ln1(out["Wl"]) * x      # output of the Hadamard layer: used in Eq.(10)-(13)
            out["z"] = self.ln2(out["Wlz"])           # "normalized attention"
        else:
            out["z"] = self.ln2(x)
        if not self.use_tra:
            out["tra"] = out["z"]
        elif self.tra_mode == "matmul":
            out["tra"] = out["z"] @ torch.sigmoid(self.W_t)  # Eq.(6)
        else:
            out["tra"] = out["z"] * torch.sigmoid(self.W_t)
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.attention(x)["tra"]
        u = nn.functional.elu(self.dense2(nn.functional.elu(self.dense1(h))))  # Eq.(7)
        return self.head(u)  # logits (softmax is inside CrossEntropyLoss) / regression value, Eq.(8)
