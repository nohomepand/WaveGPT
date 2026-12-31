"""eval8: causal spectral convolution language model.

The frequency-domain operation is applied along the *sequence* axis, not
the embedding axis.  Each block combines:

* Pre-RMSNorm
* a short causal depthwise convolution for local word order
* a causal long convolution whose kernel is a sum of damped oscillators,
  evaluated with an FFT during training
* a content-dependent gate
* optional sliding-window attention in selected layers
* a SwiGLU channel MLP

The damped-oscillator convolution has an exact recurrent form, so
generation keeps a fixed-size state per layer instead of a KV cache for
the spectral layers.  Hybrid attention layers keep a bounded KV cache.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from fourier_net import eval7, tokenizers


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (
            x
            * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            * self.weight
        )


class CausalOscillatorConv(nn.Module):
    """Causal long convolution with a damped-oscillator kernel.

    For channel ``d`` the kernel is

        k_d[t] = sum_m c[d,m] exp(-t/tau[d,m]) cos(omega[d,m] t), t >= 0

    Training evaluates the convolution with a zero-padded FFT.  The
    recurrent form keeps one complex state per channel/mode:

        s_m[n] = exp(-1/tau_m + i omega_m) s_m[n-1] + u[n]
        y[n]   = sum_m c_m Re(s_m[n])

    Both forms use the same kernel normalization, computed over the full
    configured kernel length so that they agree for any sequence length.
    """

    def __init__(self, dim: int, modes: int = 4, kernel_len: int = 512):
        super().__init__()
        if modes < 1:
            raise ValueError("modes must be at least 1")
        if kernel_len < 1:
            raise ValueError("kernel_len must be at least 1")
        self.dim = dim
        self.modes = modes
        self.kernel_len = kernel_len

        self.coeff = nn.Parameter(torch.randn(dim, modes) * 0.2)
        max_tau = max(16.0, float(kernel_len))
        base_tau = torch.logspace(0, math.log10(max_tau), modes)
        channel_shift = torch.linspace(0.7, 1.4, dim).unsqueeze(1)
        self.log_tau = nn.Parameter(
            torch.log(base_tau.unsqueeze(0) * channel_shift)
        )
        omega = torch.linspace(0.0, 1.5, modes).repeat(dim, 1)
        omega = omega + torch.randn(dim, modes) * 0.05
        self.omega = nn.Parameter(omega)

    def _raw_kernel(self, length: int, device, dtype) -> torch.Tensor:
        t = torch.arange(length, device=device, dtype=dtype).view(length, 1, 1)
        tau = torch.exp(self.log_tau).unsqueeze(0).to(dtype=dtype)
        omega = self.omega.unsqueeze(0).to(dtype=dtype)
        coeff = self.coeff.unsqueeze(0).to(dtype=dtype)
        return (coeff * torch.exp(-t / tau) * torch.cos(omega * t)).sum(dim=-1)

    def _norm_factor(self, device, dtype) -> torch.Tensor:
        full = self._raw_kernel(self.kernel_len, device, dtype)
        return torch.sqrt(full.pow(2).sum(dim=0) + 1e-8)

    def kernel(self, length: int, device=None, dtype=None) -> torch.Tensor:
        device = device or self.coeff.device
        dtype = dtype or self.coeff.dtype
        raw = self._raw_kernel(length, device, dtype)
        return raw / self._norm_factor(device, dtype).unsqueeze(0)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        # u: (batch, seq, dim)
        _, seq_len, _ = u.shape
        kernel = self.kernel(seq_len, u.device, u.dtype)  # (seq, dim)
        # Zero-pad to at least 2*seq_len so circular FFT convolution
        # becomes linear convolution; truncating to seq_len then gives
        # the causal result with no future leakage.
        n_fft = 1 << math.ceil(math.log2(max(2, 2 * seq_len)))
        spectrum_u = torch.fft.rfft(u.transpose(1, 2), n=n_fft, dim=-1)
        spectrum_k = torch.fft.rfft(kernel.transpose(0, 1), n=n_fft, dim=-1)
        y = torch.fft.irfft(
            spectrum_u * spectrum_k.unsqueeze(0), n=n_fft, dim=-1
        )
        return y[:, :, :seq_len].transpose(1, 2)

    def init_state(self, batch_size: int, device, dtype) -> torch.Tensor:
        return torch.zeros(
            batch_size,
            self.dim,
            self.modes,
            device=device,
            dtype=torch.complex64 if dtype == torch.float32 else torch.complex128,
        )

    def step(self, u_t: torch.Tensor, state: torch.Tensor):
        # u_t: (batch, dim); state: (batch, dim, modes) complex
        decay = torch.exp(
            -torch.exp(-self.log_tau).to(dtype=u_t.dtype)
            + 1j * self.omega.to(dtype=u_t.dtype)
        )
        state = state * decay.unsqueeze(0) + u_t.unsqueeze(-1).to(state.dtype)
        y = (self.coeff.to(dtype=u_t.dtype) * state.real.to(dtype=u_t.dtype)).sum(-1)
        y = y / self._norm_factor(u_t.device, u_t.dtype).unsqueeze(0)
        return y, state


class ShortDepthwiseConv(nn.Module):
    """Causal depthwise convolution for local order, kernel size 4."""

    def __init__(self, dim: int, kernel_size: int = 4):
        super().__init__()
        self.dim = dim
        self.kernel_size = kernel_size
        self.weight = nn.Parameter(torch.zeros(dim, 1, kernel_size))
        self.bias = nn.Parameter(torch.zeros(dim))
        with torch.no_grad():
            # Start as the identity so the long convolution sees the
            # unmodified local signal.
            self.weight[:, 0, -1] = 1.0

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        # u: (batch, seq, dim)
        x = u.transpose(1, 2)
        x = F.pad(x, (self.kernel_size - 1, 0))
        x = F.conv1d(x, self.weight, self.bias, groups=self.dim)
        return x.transpose(1, 2)

    def init_state(self, batch_size: int, device, dtype) -> torch.Tensor:
        return torch.zeros(
            batch_size,
            self.dim,
            self.kernel_size - 1,
            device=device,
            dtype=dtype,
        )

    def step(self, u_t: torch.Tensor, queue: torch.Tensor):
        # queue: (batch, dim, kernel_size-1), oldest first
        window = torch.cat([queue, u_t.unsqueeze(-1)], dim=-1)
        y = (window * self.weight.squeeze(1).unsqueeze(0)).sum(-1) + self.bias
        return y, window[:, :, 1:]


def _apply_rope(x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """Apply rotary embeddings. x: (batch, heads, seq, head_dim)."""
    head_dim = x.shape[-1]
    if head_dim % 2:
        raise ValueError("head_dim must be even for RoPE")
    half = head_dim // 2
    freqs = torch.exp(
        -math.log(10000.0)
        * torch.arange(half, device=x.device, dtype=torch.float32)
        / half
    )
    angles = positions.to(torch.float32).unsqueeze(-1) * freqs
    cos = angles.cos().to(x.dtype).view(1, 1, -1, half)
    sin = angles.sin().to(x.dtype).view(1, 1, -1, half)
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


class SlidingWindowAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int = 4, window: int = 128):
        super().__init__()
        if dim % num_heads:
            raise ValueError("dim must be divisible by num_heads")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        if self.head_dim % 2:
            raise ValueError("head_dim must be even")
        self.window = window
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out = nn.Linear(dim, dim)

    def _split_qkv(self, h: torch.Tensor):
        batch, seq, _ = h.shape
        qkv = self.qkv(h).view(batch, seq, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        return (
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        batch, seq, _ = h.shape
        q, k, v = self._split_qkv(h)
        positions = torch.arange(seq, device=h.device)
        q = _apply_rope(q, positions)
        k = _apply_rope(k, positions)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        dist = positions.unsqueeze(1) - positions.unsqueeze(0)
        mask = (dist < 0) | (dist >= self.window)
        scores = scores.masked_fill(mask, float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        y = torch.matmul(attn, v).transpose(1, 2).reshape(batch, seq, self.dim)
        return self.out(y)

    def step(self, h_t: torch.Tensor, position: int, cache):
        # h_t: (batch, dim); cache: (k, v) each (batch, heads, time, head_dim)
        batch = h_t.shape[0]
        qkv = self.qkv(h_t).view(batch, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=1)
        q = q.unsqueeze(2)
        k = k.unsqueeze(2)
        v = v.unsqueeze(2)
        pos = torch.tensor([position], device=h_t.device)
        q = _apply_rope(q, pos)
        k = _apply_rope(k, pos)
        if cache is None:
            k_all, v_all = k, v
        else:
            k_all = torch.cat([cache[0], k], dim=2)
            v_all = torch.cat([cache[1], v], dim=2)
        k_all = k_all[:, :, -self.window:]
        v_all = v_all[:, :, -self.window:]
        scores = torch.matmul(q, k_all.transpose(-2, -1)) / math.sqrt(
            self.head_dim
        )
        attn = torch.softmax(scores, dim=-1)
        y = torch.matmul(attn, v_all).reshape(batch, self.dim)
        return self.out(y), (k_all, v_all)


class SpectralBlockV2(nn.Module):
    def __init__(
        self,
        dim: int,
        *,
        modes: int = 4,
        kernel_len: int = 512,
        hidden_dim: int | None = None,
        use_attention: bool = False,
        num_heads: int = 4,
        attention_window: int = 128,
        residual_scale: float = 1.0,
    ):
        super().__init__()
        self.dim = dim
        self.use_attention = use_attention
        hidden_dim = hidden_dim or max(dim, (8 * dim // 3 + 7) // 8 * 8)

        self.norm1 = RMSNorm(dim)
        self.in_proj = nn.Linear(dim, 2 * dim)
        self.short_conv = ShortDepthwiseConv(dim, kernel_size=4)
        self.long_conv = CausalOscillatorConv(dim, modes=modes, kernel_len=kernel_len)
        self.out_proj = nn.Linear(dim, dim)

        self.norm_attn = RMSNorm(dim) if use_attention else None
        self.attention = (
            SlidingWindowAttention(dim, num_heads=num_heads, window=attention_window)
            if use_attention
            else None
        )

        self.norm2 = RMSNorm(dim)
        self.mlp_in = nn.Linear(dim, 2 * hidden_dim)
        self.mlp_out = nn.Linear(hidden_dim, dim)

        with torch.no_grad():
            self.out_proj.weight.mul_(residual_scale)
            self.mlp_out.weight.mul_(residual_scale)
            if self.attention is not None:
                self.attention.out.weight.mul_(residual_scale)

    def _mlp(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm2(x)
        a, b = self.mlp_in(h).chunk(2, dim=-1)
        return self.mlp_out(F.silu(a) * b)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        u, v = self.in_proj(h).chunk(2, dim=-1)
        u = self.short_conv(u)
        y = v * F.silu(self.long_conv(u))
        x = x + self.out_proj(y)
        if self.attention is not None:
            x = x + self.attention(self.norm_attn(x))
        x = x + self._mlp(x)
        return x

    def init_state(self, batch_size: int, device, dtype) -> dict:
        return {
            "short_queue": self.short_conv.init_state(batch_size, device, dtype),
            "conv_state": self.long_conv.init_state(batch_size, device, dtype),
            "attn_cache": None,
        }

    def step(self, x_t: torch.Tensor, position: int, state: dict):
        h = self.norm1(x_t)
        u, v = self.in_proj(h).chunk(2, dim=-1)
        u, short_queue = self.short_conv.step(u, state["short_queue"])
        mixed, conv_state = self.long_conv.step(u, state["conv_state"])
        y = v * F.silu(mixed)
        x_t = x_t + self.out_proj(y)

        attn_cache = state["attn_cache"]
        if self.attention is not None:
            attn_y, attn_cache = self.attention.step(
                self.norm_attn(x_t), position, attn_cache
            )
            x_t = x_t + attn_y

        x_t = x_t + self._mlp(x_t)
        return x_t, {
            "short_queue": short_queue,
            "conv_state": conv_state,
            "attn_cache": attn_cache,
        }


class SpectralLMV2(nn.Module):
    """Fixed-size spectral-convolution language model (eval8)."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 128,
        num_layers: int = 4,
        max_len: int = 512,
        *,
        modes: int = 4,
        hidden_dim: int | None = None,
        attention_every: int = 4,
        attention_window: int = 128,
        num_heads: int = 4,
        tie_embeddings: bool = True,
    ):
        super().__init__()
        if vocab_size < 1 or embed_dim < 1 or num_layers < 1 or max_len < 1:
            raise ValueError("vocab_size, embed_dim, num_layers and max_len must be positive")
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.num_layers = num_layers
        self.max_len = max_len
        self.modes = modes
        self.hidden_dim = hidden_dim or max(
            embed_dim, (8 * embed_dim // 3 + 7) // 8 * 8
        )
        self.attention_every = attention_every
        self.attention_window = attention_window
        self.num_heads = num_heads
        self.tie_embeddings = tie_embeddings

        self.embed = nn.Embedding(vocab_size, embed_dim)
        nn.init.normal_(self.embed.weight, std=0.02)
        self.pos_embed = nn.Parameter(torch.randn(max_len, embed_dim) * 0.02)

        residual_scale = 1.0 / math.sqrt(2 * num_layers)
        self.blocks = nn.ModuleList(
            [
                SpectralBlockV2(
                    embed_dim,
                    modes=modes,
                    kernel_len=max_len,
                    hidden_dim=self.hidden_dim,
                    use_attention=(
                        attention_every > 0
                        and (layer + 1) % attention_every == 0
                    ),
                    num_heads=num_heads,
                    attention_window=attention_window,
                    residual_scale=residual_scale,
                )
                for layer in range(num_layers)
            ]
        )
        self.final_norm = RMSNorm(embed_dim)
        self.lm_head = nn.Linear(embed_dim, vocab_size, bias=False)
        if tie_embeddings:
            self.lm_head.weight = self.embed.weight
        else:
            nn.init.normal_(self.lm_head.weight, std=0.02)

    def config_dict(self) -> dict:
        return {
            "vocab_size": self.vocab_size,
            "embed_dim": self.embed_dim,
            "num_layers": self.num_layers,
            "max_len": self.max_len,
            "modes": self.modes,
            "hidden_dim": self.hidden_dim,
            "attention_every": self.attention_every,
            "attention_window": self.attention_window,
            "num_heads": self.num_heads,
            "tie_embeddings": self.tie_embeddings,
        }

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        seq_len = idx.shape[1]
        if seq_len > self.max_len:
            raise ValueError(
                f"sequence length {seq_len} exceeds max_len {self.max_len}"
            )
        x = self.embed(idx) + self.pos_embed[:seq_len].unsqueeze(0)
        for block in self.blocks:
            x = block(x)
        return self.lm_head(self.final_norm(x))

    @torch.no_grad()
    def init_states(self, batch_size: int, device):
        dtype = self.embed.weight.dtype
        return [
            block.init_state(batch_size, device, dtype) for block in self.blocks
        ]

    @torch.no_grad()
    def step_recurrent(self, token_ids: torch.Tensor, position: int, states):
        if position >= self.max_len:
            raise ValueError(
                f"position {position} exceeds max_len {self.max_len}"
            )
        x = self.embed(token_ids) + self.pos_embed[position]
        new_states = []
        for block, state in zip(self.blocks, states):
            x, new_state = block.step(x, position, state)
            new_states.append(new_state)
        return self.lm_head(self.final_norm(x)), new_states


def _validation_loss(model, data, device, seq_len: int, batch_size: int) -> float:
    model.eval()
    available = data.numel() - seq_len
    if available <= 0:
        raise ValueError("Validation data is too short")
    count = min(64, available)
    positions = torch.linspace(0, available - 1, count, dtype=torch.long)
    losses = []
    with torch.no_grad():
        for start in range(0, count, batch_size):
            chunk = positions[start:start + batch_size]
            inputs = torch.stack(
                [data[i:i + seq_len] for i in chunk]
            ).to(device)
            targets = torch.stack(
                [data[i + 1:i + seq_len + 1] for i in chunk]
            ).to(device)
            logits = model(inputs)
            losses.append(
                F.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]),
                    targets.reshape(-1),
                ).item()
            )
    model.train()
    return sum(losses) / len(losses)


def train_model(
    model: SpectralLMV2,
    train_data: torch.Tensor,
    validation_data: torch.Tensor,
    device,
    *,
    epochs: int = 10,
    seq_len: int = 128,
    batch_size: int = 32,
    learning_rate: float = 2e-3,
    weight_decay: float = 0.01,
    seed: int = 0,
) -> list[dict]:
    if epochs < 1 or seq_len < 1 or batch_size < 1:
        raise ValueError("epochs, seq_len and batch_size must be positive")
    if seq_len > model.max_len:
        raise ValueError("seq_len must not exceed model.max_len")
    if train_data.numel() <= seq_len or validation_data.numel() <= seq_len:
        raise ValueError("Training and validation data must exceed seq_len")

    decay_params = []
    no_decay_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or name.endswith(
            (".coeff", ".log_tau", ".omega")
        ):
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=learning_rate,
        betas=(0.9, 0.95),
    )

    steps_per_epoch = max(1, train_data.numel() // (seq_len * batch_size))
    total_steps = epochs * steps_per_epoch
    warmup_steps = max(1, int(total_steps * 0.05))

    def lr_factor(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return 0.1 + 0.9 * cosine

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    generator = torch.Generator().manual_seed(seed)
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for _ in range(steps_per_epoch):
            starts = torch.randint(
                train_data.numel() - seq_len,
                (batch_size,),
                generator=generator,
            )
            inputs = torch.stack(
                [train_data[i:i + seq_len] for i in starts]
            ).to(device)
            targets = torch.stack(
                [train_data[i + 1:i + seq_len + 1] for i in starts]
            ).to(device)
            logits = model(inputs)
            loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                targets.reshape(-1),
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()

        train_loss = total_loss / steps_per_epoch
        val_loss = _validation_loss(
            model, validation_data, device, seq_len, batch_size
        )
        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": val_loss,
            "learning_rate": optimizer.param_groups[0]["lr"],
        }
        history.append(record)
        print(
            f"epoch {epoch}: loss={train_loss:.4f} "
            f"validation_loss={val_loss:.4f} lr={record['learning_rate']:.6g}"
        )
    return history


def load_or_train_model(
    tokenizer: tokenizers.tokenizer._Encoder,
    data: torch.Tensor,
    device,
    *,
    dataset_name: str,
    epochs: int = 10,
    seq_len: int = 128,
    batch_size: int = 32,
    learning_rate: float = 2e-3,
    embed_dim: int = 128,
    num_layers: int = 4,
    max_len: int = 512,
    attention_every: int = 4,
    cache_root: Path | None = None,
):
    validation_fraction = 0.1
    split_index = int(data.numel() * (1.0 - validation_fraction))
    split_index = max(seq_len + 1, min(split_index, data.numel() - seq_len - 1))
    train_data = data[:split_index]
    validation_data = data[split_index:]

    tokenizer_data = eval7.tokenizer_to_bytes(tokenizer)
    tokenizer_type = f"{type(tokenizer).__module__}.{type(tokenizer).__qualname__}"
    config = {
        "vocab_size": tokenizer.vocab_size,
        "embed_dim": embed_dim,
        "num_layers": num_layers,
        "max_len": max_len,
        "attention_every": attention_every,
    }
    metadata = {
        "model_version": 1,
        "dataset_name": dataset_name,
        "dataset_sha256": hashlib.sha256(data.numpy().tobytes()).hexdigest(),
        "tokenizer_sha256": hashlib.sha256(tokenizer_data).hexdigest(),
        "tokenizer_type": tokenizer_type,
        "config": config,
        "epochs": epochs,
        "seq_len": seq_len,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "validation_fraction": validation_fraction,
        "train_token_count": int(train_data.numel()),
        "validation_token_count": int(validation_data.numel()),
    }
    cache_key = hashlib.sha256(
        json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:20]
    if cache_root is None:
        cache_root = (
            Path(__file__).resolve().parents[2] / "data" / "eval8_cache"
        )
    cache_path = cache_root / cache_key / "model.pt"

    model = SpectralLMV2(
        tokenizer.vocab_size,
        embed_dim=embed_dim,
        num_layers=num_layers,
        max_len=max_len,
        attention_every=attention_every,
    ).to(device)

    if cache_path.is_file():
        checkpoint = torch.load(cache_path, map_location=device, weights_only=True)
        if checkpoint.get("metadata") != metadata:
            raise RuntimeError(f"Training cache metadata mismatch: {cache_path}")
        cached_tokenizer_data = checkpoint.get("tokenizer")
        if not isinstance(cached_tokenizer_data, bytes):
            raise RuntimeError(f"Training cache does not contain a tokenizer: {cache_path}")
        cached_tokenizer = eval7.load_tokenizer_bytes(
            type(tokenizer), cached_tokenizer_data
        )
        model.load_state_dict(checkpoint["state_dict"])
        print(f"同一の学習条件のキャッシュを読み込みました: {cache_path}")
        return model, cached_tokenizer

    history = train_model(
        model,
        train_data,
        validation_data,
        device,
        epochs=epochs,
        seq_len=seq_len,
        batch_size=batch_size,
        learning_rate=learning_rate,
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "metadata": metadata,
        "history": history,
        "tokenizer": tokenizer_data,
        "state_dict": {
            name: tensor.detach().cpu()
            for name, tensor in model.state_dict().items()
        },
    }
    temporary_path = cache_path.with_suffix(".tmp")
    torch.save(checkpoint, temporary_path)
    temporary_path.replace(cache_path)
    print(f"学習済みモデルをキャッシュしました: {cache_path}")
    return model, tokenizer


@torch.no_grad()
def complete(
    model: SpectralLMV2,
    tokenizer: tokenizers.tokenizer._Encoder,
    prompt: str,
    device,
    max_new_tokens: int = 160,
    temperature: float = 0.8,
    top_k: int = 8,
) -> str:
    token_ids = [int(token_id) for token_id in tokenizer.encode(prompt)]
    if len(token_ids) == 0:
        raise ValueError("Prompt must contain at least one character")
    token_ids = [
        token_id if 0 <= token_id < model.vocab_size else 1
        for token_id in token_ids
    ]
    # Keep room for generation within the positional embedding range.
    max_prompt = max(1, model.max_len - max_new_tokens)
    token_ids = token_ids[-max_prompt:]
    decoder = tokenizer.getDecoder()

    model.eval()
    states = model.init_states(1, device)
    logits = None
    for position, token_id in enumerate(token_ids):
        logits, states = model.step_recurrent(
            torch.tensor([token_id], dtype=torch.long, device=device),
            position,
            states,
        )

    generated_ids = []
    position = len(token_ids)
    for _ in range(max_new_tokens):
        if position >= model.max_len:
            break
        scaled = logits / temperature
        top_values, _ = torch.topk(
            scaled.squeeze(0), min(top_k, scaled.shape[-1])
        )
        scaled = scaled.clone()
        scaled[scaled < top_values[-1]] = float("-inf")
        probabilities = F.softmax(scaled.squeeze(0), dim=-1)
        next_token = torch.multinomial(probabilities, num_samples=1)
        next_id = int(next_token.item())
        generated_ids.append(next_id)
        generated_text = decoder.decode(generated_ids)
        if "\n" in generated_text:
            return generated_text.split("\n", 1)[0].strip()
        logits, states = model.step_recurrent(next_token, position, states)
        position += 1
    return decoder.decode(generated_ids).strip()


def benchmark() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== eval8 因果FFT畳み込み言語モデル: {device} ===")
    print("データセットを選択してください:")
    for key, (label, dataset_name) in eval7.DATASET_CHOICES.items():
        suffix = dataset_name or "データセット名を入力"
        print(f"{key}: {label} ({suffix})")
    dataset_choice = input("選択 [1]: ").strip() or "1"
    if dataset_choice not in eval7.DATASET_CHOICES:
        raise ValueError("1, 2, または 3を選択してください")

    if dataset_choice == "1":
        max_conversations = eval7._read_positive_int("学習する会話数", 500)
        source_texts = eval7.load_japanese_conversations(max_conversations)
        source_label = (
            f"conversation:{eval7.CONVERSATION_DATASET}:{max_conversations}"
        )
    elif dataset_choice == "2":
        max_documents = eval7._read_positive_int("学習するWikipedia文書数", 1000)
        source_texts = eval7.load_wikipedia_texts(max_documents)
        source_label = (
            f"wikipedia:izumi-lab/wikipedia-ja-20230720:{max_documents}"
        )
    else:
        dataset_name = input("Hugging Faceデータセット名: ").strip()
        max_documents = eval7._read_positive_int("学習する文書数", 1000)
        source_texts = eval7.load_custom_huggingface_texts(
            dataset_name, max_documents
        )
        source_label = f"custom:{dataset_name}:{max_documents}"

    conversation_text = "\n".join(source_texts)
    from .tokenizers import text

    tokenizer = text.TextEncoder(vocab_size=8000)
    tokenizer_cache_dir = (
        Path(__file__).resolve().parents[2] / "data" / "tokenizers_cache"
    )
    tokenizer = eval7.load_or_fit_tokenizer(
        encoder=tokenizer,
        text=conversation_text,
        text_splits=1000,
        cache_dir=tokenizer_cache_dir,
    )
    data = torch.tensor(tokenizer.encode(conversation_text), dtype=torch.long)
    print(
        f"学習データ: {len(source_texts)} 件 / {data.numel():,} トークン / "
        f"語彙数 {tokenizer.vocab_size:,}"
    )
    print(f"データソース: {source_label}")

    epochs = eval7._read_positive_int("学習epoch数", 10)
    embed_dim = eval7._read_positive_int("embed_dim", 128)
    num_layers = eval7._read_positive_int("層数", 4)
    seq_len = eval7._read_positive_int("系列長", 128)
    print("ハイブリッドAttention [1: 4層に1層 / 2: 使わない]")
    attention_every = 4 if input("選択 [1]: ").strip() != "2" else 0

    model, tokenizer = load_or_train_model(
        tokenizer,
        data,
        device,
        dataset_name=source_label,
        epochs=epochs,
        seq_len=seq_len,
        embed_dim=embed_dim,
        num_layers=num_layers,
        max_len=max(512, seq_len),
        attention_every=attention_every,
    )
    print("終了するには /exit または /quit を入力してください。")

    conversation = ""
    while True:
        try:
            user_text = input("\nあなた: ").strip()
        except EOFError:
            print()
            break
        if user_text.lower() in {"/exit", "/quit"}:
            break
        if not user_text:
            continue
        conversation += f"ユーザー: {user_text}\nアシスタント:"
        answer = complete(model, tokenizer, conversation, device)
        print(f"アシスタント: {answer or '（応答を生成できませんでした）'}")
        conversation += f"{answer}\n"


if __name__ == "__main__":
    benchmark()
