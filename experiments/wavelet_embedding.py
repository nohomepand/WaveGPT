"""Experimental Haar-wavelet embedding parameterization for eval8.

This is intentionally outside the repository while the real-data baseline
is running, so importing eval8 for the remaining baseline models cannot be
affected.  The embedding matrix is parameterized as

    E = C @ B.T

where C contains wavelet coefficients and B is the orthonormal Haar basis.
With all coefficients retained this is a reparameterization, not a smaller
model.  The useful hypotheses to test are band-dependent initialization,
band gains/regularization, and dropping or quantizing detail bands.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from fourier_net.eval8 import SpectralLMV2


def haar_basis(dim: int) -> torch.Tensor:
    if dim < 2 or dim & (dim - 1):
        raise ValueError("dim must be a power of two >= 2")
    basis = torch.empty(dim, dim)
    basis[0] = 1.0 / math.sqrt(dim)
    row = 1
    support = dim
    while support >= 2:
        half = support // 2
        amplitude = 1.0 / math.sqrt(support)
        for start in range(0, dim, support):
            vector = torch.zeros(dim)
            vector[start:start + half] = amplitude
            vector[start + half:start + support] = -amplitude
            basis[row] = vector
            row += 1
        support //= 2
    return basis


def dct_basis(dim: int) -> torch.Tensor:
    """Orthonormal DCT-II basis rows [DC, low freq, ..., high freq]."""
    n = torch.arange(dim, dtype=torch.float32)
    basis = torch.cos(math.pi * (n.unsqueeze(0) + 0.5) * n.unsqueeze(1) / dim)
    basis = basis * math.sqrt(2.0 / dim)
    basis[0] *= 1.0 / math.sqrt(2.0)
    return basis


def band_scales(dim: int, detail_decay: float = 0.7) -> torch.Tensor:
    """Scale for [approximation, coarse detail, ..., finest detail]."""
    scales = torch.empty(dim)
    scales[0] = 1.0
    row = 1
    level = 0
    support = dim
    while support >= 2:
        count = dim // support
        scales[row:row + count] = detail_decay ** level
        row += count
        level += 1
        support //= 2
    return scales


class WaveletSpectralLM(SpectralLMV2):
    def __init__(
        self,
        *args,
        detail_decay: float = 0.7,
        active_coeffs: int | None = None,
        basis: str = "haar",
        **kwargs,
    ):
        kwargs["tie_embeddings"] = True
        super().__init__(*args, **kwargs)
        dim = self.embed_dim
        self.active_coeffs = active_coeffs or dim
        if not 1 <= self.active_coeffs <= dim:
            raise ValueError("active_coeffs must be within embed_dim")
        basis_fn = dct_basis if basis == "dct" else haar_basis
        self.register_buffer("haar_basis", basis_fn(dim))
        self.register_buffer(
            "coeff_scales", band_scales(dim, detail_decay=detail_decay)
        )
        # Replace the ordinary embedding parameter with wavelet coeffs.
        # Approximation/coarse bands start larger than fine details.
        coeff = torch.randn(self.vocab_size, dim) * 0.02
        coeff = coeff * self.coeff_scales.unsqueeze(0)
        self.wavelet_coeff = nn.Parameter(coeff)
        self.band_gain = nn.Parameter(torch.ones(dim))
        # Remove the inherited embedding/head parameters from optimization;
        # forward/step below use embedding_matrix() for both directions.
        self.embed.weight.requires_grad_(False)
        self.lm_head.weight.requires_grad_(False)

    def embedding_matrix(self) -> torch.Tensor:
        coeff = self.wavelet_coeff * self.band_gain.unsqueeze(0)
        if self.active_coeffs < self.embed_dim:
            coeff = coeff.clone()
            coeff[:, self.active_coeffs:] = 0
        return coeff @ self.haar_basis

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        seq_len = idx.shape[1]
        if seq_len > self.max_len:
            raise ValueError(
                f"sequence length {seq_len} exceeds max_len {self.max_len}"
            )
        embedding = self.embedding_matrix()
        x = F.embedding(idx, embedding) + self.pos_embed[:seq_len].unsqueeze(0)
        for block in self.blocks:
            x = block(x)
        return self.final_norm(x) @ embedding.T

    @torch.no_grad()
    def step_recurrent(self, token_ids: torch.Tensor, position: int, states):
        if position >= self.max_len:
            raise ValueError(
                f"position {position} exceeds max_len {self.max_len}"
            )
        embedding = self.embedding_matrix()
        x = F.embedding(token_ids, embedding) + self.pos_embed[position]
        new_states = []
        for block, state in zip(self.blocks, states):
            x, new_state = block.step(x, position, state)
            new_states.append(new_state)
        return self.final_norm(x) @ embedding.T, new_states

    def detail_regularization(self, strength: float = 1e-4) -> torch.Tensor:
        """Penalize fine-detail energy more than coarse bands."""
        weights = 1.0 / self.coeff_scales.clamp(min=1e-3)
        # Sum over coefficients per token, mean over vocab: at init this is
        # ~0.05 * strength, so strength ~0.5 is a visible but not dominant
        # penalty next to CE ~4-8. (Plain .mean() over all elements would
        # shrink it by embed_dim and make it negligible.)
        return strength * (self.wavelet_coeff.pow(2) * weights).sum(dim=1).mean()
