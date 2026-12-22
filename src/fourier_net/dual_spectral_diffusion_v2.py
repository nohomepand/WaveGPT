"""
Dual-Spectral Diffusion (DSD) v2 — パラメタライズされた完全実装 (PyTorch)

主な特徴:
1. DataDCT1D / DataDCT2D: 正規直交 DCT-II / IDCT-III 層（可逆・エネルギー保存）
2. BandDiffusionConfig:
   周波数帯域ごとの拡散スケジュール・打ち切り（カットオフ）・窓関数・枝刈り閾値・
   計算予算・FLOPs正則化をすべて外部からパラメタライズするデータクラス
3. MetaSpectralProfileGenerator:
   データの実測エネルギーカーブと budget / t からメタ 1D-DCT 係数を抽出し、
   滑らかな窓関数（rect / raised_cosine / hann / tukey）ベースの帯域透過マスク M(k, t) を生成
4. DynamicPrunedDiTBlock:
   M(k, t) < prune_threshold の周波数トークンを Attention / MLP から動的に枝刈りして
   O(K^2) の計算量を削減し、Active Token 率と推定 FLOPs 比を返すブロック
5. DualSpectralDiffusionModel:
   学習 (training_loss) ・ EMA オンライン統計更新 ・ 逆拡散サンプリング (sample) まで一貫実装
"""

from __future__ import annotations
from dataclasses import dataclass, asdict
import math
from typing import Dict, List, Literal, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

WindowType = Literal["rect", "raised_cosine", "hann", "tukey"]
ScheduleType = Literal["uniform", "low_freq_preserve", "high_freq_fast", "cosine"]


# ============================================================
# 0. パラメタライズ設定 (BandDiffusionConfig)
# ============================================================

@dataclass
class BandDiffusionConfig:
    """周波数帯域ごとの拡散・打ち切り・窓関数・高速化を一括制御する設定"""
    num_freqs: int = 32
    meta_dim: int = 8
    token_dim: int = 64
    num_layers: int = 3
    num_heads: int = 4

    # 帯域打ち切り & 窓関数（ギブス現象制御）
    window_type: WindowType = "raised_cosine"
    cutoff_ratio: float = 0.65       # 基本カットオフ (0, 1]
    rolloff_width: float = 0.20      # 窓のロールオフ幅 (Raised-Cosine / Tukey用)
    min_cutoff_ratio: float = 0.12   # 序盤(t=1)でも残す最小帯域

    # 周波数帯域ごとの拡散スケジュール
    schedule_type: ScheduleType = "low_freq_preserve"
    beta_start: float = 1e-4
    beta_end: float = 0.02
    freq_gamma: float = 1.5          # 帯域ごとの減衰強さ（大きいほど高周波が早く壊れる）

    # 高速化（動的トークン枝刈り & 予算制御）
    budget: float = 0.70             # 計算予算 B ∈ (0, 1]（小さいほど強圧縮・高速）
    prune_threshold: float = 0.05    # M(k, t) がこの値未満のトークンを枝刈り
    progressive_power: float = 1.0   # 時刻 t に応じたカットオフ縮小の効き具合

    # 学習損失の重み
    freq_loss_alpha: float = 0.5     # 低周波重視重み w_k = 1 / (1 + alpha * k_norm)
    flops_lambda: float = 0.01       # FLOPs（計算量）正則化の強さ

    # オンライン（ストリーム）統計更新用 EMA 減衰率
    ema_decay: float = 0.95

    def to_dict(self) -> Dict:
        return asdict(self)


# ============================================================
# 1. 正規直交 DCT-II / IDCT-III 層
# ============================================================

def build_dct_matrix(n: int, device=None, dtype=None) -> torch.Tensor:
    """正規直交 DCT-II 変換行列 C (C @ C.T = I)"""
    k = torch.arange(n, device=device, dtype=torch.float64)[:, None]
    i = torch.arange(n, device=device, dtype=torch.float64)[None, :]
    C = torch.cos(math.pi * (2.0 * i + 1.0) * k / (2.0 * n))
    C[0, :] *= math.sqrt(1.0 / n)
    C[1:, :] *= math.sqrt(2.0 / n)
    return C.to(dtype=dtype or torch.float32)


class DataDCT1D(nn.Module):
    def __init__(self, length: int):
        super().__init__()
        self.length = length
        C = build_dct_matrix(length)
        self.register_buffer("C", C)
        self.register_buffer("C_inv", C.T)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.matmul(x, self.C.T)

    def inverse(self, y: torch.Tensor) -> torch.Tensor:
        return torch.matmul(y, self.C_inv.T)


class DataDCT2D(nn.Module):
    def __init__(self, height: int, width: int):
        super().__init__()
        self.register_buffer("C_h", build_dct_matrix(height))
        self.register_buffer("C_w", build_dct_matrix(width))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.matmul(torch.matmul(self.C_h, x), self.C_w.T)

    def inverse(self, y: torch.Tensor) -> torch.Tensor:
        return torch.matmul(torch.matmul(self.C_h.T, y), self.C_w)


# ============================================================
# 2. 周波数帯域ごとのノイズスケジュール & 窓関数
# ============================================================

def compute_window_mask(
    k_grid: torch.Tensor,          # [1, K] in [0, 1]
    cutoff: torch.Tensor,          # [B, 1] in (0, 1]
    rolloff: torch.Tensor,         # [B, 1] in (0, 1]
    window_type: WindowType = "raised_cosine",
) -> torch.Tensor:
    """ギブス現象を抑制する各種帯域透過マスク M(k, t) ∈ [0, 1] を生成"""
    if window_type == "rect":
        return (k_grid <= cutoff).to(cutoff.dtype)

    if window_type == "raised_cosine":
        half_w = 0.5 * torch.clamp(rolloff, min=1e-4)
        low = cutoff - half_w
        high = cutoff + half_w
        u = torch.clamp((k_grid - low) / (high - low + 1e-6), 0.0, 1.0)
        return 0.5 * (1.0 + torch.cos(math.pi * u))

    if window_type == "hann":
        end = torch.clamp(cutoff + 0.5 * rolloff, min=1e-4, max=1.0)
        u = torch.clamp(k_grid / end, 0.0, 1.0)
        return 0.5 * (1.0 + torch.cos(math.pi * u))

    if window_type == "tukey":
        # 低周波は平坦に 1.0 を保ち、遷移帯のみコサイン減衰
        flat_end = torch.clamp(cutoff - rolloff, min=0.0)
        u = torch.clamp((k_grid - flat_end) / (cutoff - flat_end + 1e-6), 0.0, 1.0)
        return torch.where(k_grid <= flat_end, torch.ones_like(u), 0.5 * (1.0 + torch.cos(math.pi * u)))

    raise ValueError(f"Unknown window_type: {window_type}")


def compute_band_alpha_bar(
    t_norm: torch.Tensor,          # [B, 1] in [0, 1] (1=純ノイズ, 0=クリーン)
    k_grid: torch.Tensor,          # [1, K] in [0, 1]
    schedule_type: ScheduleType = "low_freq_preserve",
    freq_gamma: float = 1.5,
) -> torch.Tensor:
    """
    ベーススケジュール ᾱ_t を周波数 k に応じて変調した ᾱ_{t,k} を返す。
    """
    if schedule_type == "cosine":
        base = torch.cos((t_norm * 0.98 + 0.008) / 1.008 * math.pi * 0.5) ** 2
    else:
        base = torch.clamp(1.0 - 0.98 * t_norm, min=1e-4, max=1.0)

    if schedule_type == "uniform" or schedule_type == "cosine":
        return base.expand(-1, k_grid.size(1))

    if schedule_type == "low_freq_preserve":
        # 高周波ほど早くノイズ化（exponent > 1 で急減衰）
        exponent = 1.0 + freq_gamma * k_grid
        return torch.clamp(base ** exponent, min=1e-4, max=1.0)

    if schedule_type == "high_freq_fast":
        # 低周波もやや早く落とし、終盤で高周波を急回復させるテスト用
        exponent = 1.0 + freq_gamma * (1.0 - k_grid)
        return torch.clamp(base ** exponent, min=1e-4, max=1.0)

    raise ValueError(f"Unknown schedule_type: {schedule_type}")


# ============================================================
# 3. メタ 1D-DCT プロファイル生成器
# ============================================================

class MetaSpectralProfileGenerator(nn.Module):
    def __init__(self, cfg: BandDiffusionConfig):
        super().__init__()
        self.cfg = cfg
        C_full = build_dct_matrix(cfg.num_freqs)
        self.register_buffer("meta_basis", C_full[:cfg.meta_dim, :])  # [J, K]
        self.register_buffer("k_grid", torch.linspace(0.0, 1.0, cfg.num_freqs).unsqueeze(0))  # [1, K]

        self.ctrl_net = nn.Sequential(
            nn.Linear(cfg.meta_dim + 2, 64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
            nn.Linear(64, 2),  # [delta_cutoff, delta_rolloff]
        )
        # 初期状態では設定値 (cutoff_ratio, rolloff_width) 付近から開始させる
        nn.init.zeros_(self.ctrl_net[-1].weight)
        nn.init.zeros_(self.ctrl_net[-1].bias)

    def encode_spectrum(self, freq_energy: torch.Tensor) -> torch.Tensor:
        log_e = torch.log1p(torch.clamp(freq_energy, min=0.0))
        return torch.matmul(log_e, self.meta_basis.T)  # [B, meta_dim]

    def forward(
        self,
        freq_energy: torch.Tensor,  # [B, K]
        t_norm: torch.Tensor,       # [B, 1]
        budget: Optional[torch.Tensor] = None,
        cutoff_override: Optional[float] = None,
        rolloff_override: Optional[float] = None,
        window_type_override: Optional[WindowType] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B = freq_energy.size(0)
        if budget is None:
            budget = torch.full((B, 1), self.cfg.budget, device=freq_energy.device, dtype=freq_energy.dtype)

        z_meta = self.encode_spectrum(freq_energy)
        delta = self.ctrl_net(torch.cat([z_meta, t_norm, budget], dim=-1))

        base_c = cutoff_override if cutoff_override is not None else self.cfg.cutoff_ratio
        base_r = rolloff_override if rolloff_override is not None else self.cfg.rolloff_width

        # 予算と時刻 t に応じたカットオフ縮小 (Coarse-to-Fine)
        prog_scale = 1.0 - 0.55 * (t_norm ** self.cfg.progressive_power)
        cutoff = torch.clamp(
            (base_c + 0.15 * torch.tanh(delta[:, :1])) * (0.35 + 0.65 * budget) * prog_scale,
            min=self.cfg.min_cutoff_ratio,
            max=1.0,
        )
        rolloff = torch.clamp(base_r + 0.10 * torch.tanh(delta[:, 1:2]), min=0.02, max=0.50)

        w_type = window_type_override or self.cfg.window_type
        mask = compute_window_mask(self.k_grid, cutoff, rolloff, window_type=w_type)
        return mask, z_meta, cutoff, rolloff


# ============================================================
# 4. 動的トークン枝刈り付き DiT ブロック
# ============================================================

class AdaLNZero(nn.Module):
    def __init__(self, cond_dim: int, hidden_dim: int):
        super().__init__()
        self.proj = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, hidden_dim * 6),
        )
        nn.init.zeros_(self.proj[-1].weight)
        nn.init.zeros_(self.proj[-1].bias)

    def forward(self, cond: torch.Tensor):
        return self.proj(cond).chunk(6, dim=-1)


class DynamicPrunedDiTBlock(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        cond_dim: int,
        mlp_ratio: float = 4.0,
        prune_threshold: float = 0.05,
    ):
        super().__init__()
        self.prune_threshold = prune_threshold
        self.norm1 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.attn = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        mlp_h = int(hidden_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, mlp_h),
            nn.GELU(),
            nn.Linear(mlp_h, hidden_dim),
        )
        self.adaln = AdaLNZero(cond_dim, hidden_dim)

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        mask: torch.Tensor,
        prune_threshold: Optional[float] = None,
    ) -> Tuple[torch.Tensor, float, float]:
        _, K, _ = x.shape
        th = self.prune_threshold if prune_threshold is None else prune_threshold
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaln(cond)

        keep = (mask.max(dim=0).values >= th)
        if not keep.any():
            keep[0] = True
        keep_idx = torch.nonzero(keep, as_tuple=False).squeeze(-1)
        active_ratio = float(keep_idx.numel()) / float(K)
        attn_flops_ratio = active_ratio * active_ratio  # O(K^2) の推定比

        x_sub = x[:, keep_idx, :]
        h = self.norm1(x_sub) * (1.0 + scale_msa.unsqueeze(1)) + shift_msa.unsqueeze(1)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x_sub = x_sub + gate_msa.unsqueeze(1) * attn_out

        h2 = self.norm2(x_sub) * (1.0 + scale_mlp.unsqueeze(1)) + shift_mlp.unsqueeze(1)
        x_sub = x_sub + gate_mlp.unsqueeze(1) * self.mlp(h2)

        out = x.clone()
        out[:, keep_idx, :] = x_sub
        return out, active_ratio, attn_flops_ratio


# ============================================================
# 5. 統合モデル: DualSpectralDiffusionModel
# ============================================================

class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t_norm: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t_norm.device, dtype=t_norm.dtype) / max(1, half - 1)
        )
        args = t_norm * freqs.unsqueeze(0) * 100.0
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class DualSpectralDiffusionModel(nn.Module):
    def __init__(self, cfg: BandDiffusionConfig):
        super().__init__()
        self.cfg = cfg
        self.dct = DataDCT1D(cfg.num_freqs)
        self.meta_gen = MetaSpectralProfileGenerator(cfg)

        # ストリーム逐次学習用の周波数エネルギー EMA 統計
        self.register_buffer("ema_freq_energy", torch.ones(1, cfg.num_freqs))
        self.register_buffer("k_grid", torch.linspace(0.0, 1.0, cfg.num_freqs).unsqueeze(0))

        self.in_proj = nn.Linear(1, cfg.token_dim)
        self.freq_pos = nn.Parameter(torch.randn(1, cfg.num_freqs, cfg.token_dim) * 0.02)
        self.time_emb = SinusoidalTimeEmbedding(cfg.token_dim)
        self.cond_proj = nn.Sequential(
            nn.Linear(cfg.token_dim + cfg.meta_dim, cfg.token_dim),
            nn.SiLU(),
            nn.Linear(cfg.token_dim, cfg.token_dim),
        )

        self.blocks = nn.ModuleList([
            DynamicPrunedDiTBlock(
                hidden_dim=cfg.token_dim,
                num_heads=cfg.num_heads,
                cond_dim=cfg.token_dim,
                prune_threshold=cfg.prune_threshold,
            )
            for _ in range(cfg.num_layers)
        ])

        self.out_norm = nn.LayerNorm(cfg.token_dim)
        self.out_proj = nn.Linear(cfg.token_dim, 1)

    @torch.no_grad()
    def update_stream_stats(self, y_0: torch.Tensor) -> None:
        """ストリーム入力のミニバッチごとに周波数エネルギーを EMA 更新"""
        batch_e = (y_0 ** 2).mean(dim=0, keepdim=True)
        d = self.cfg.ema_decay
        self.ema_freq_energy.mul_(d).add_(batch_e, alpha=1.0 - d)

    def predict_eps(
        self,
        y_t: torch.Tensor,
        t_norm: torch.Tensor,
        budget: Optional[torch.Tensor] = None,
        cutoff_override: Optional[float] = None,
        rolloff_override: Optional[float] = None,
        window_type_override: Optional[WindowType] = None,
        prune_threshold: Optional[float] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        B = y_t.size(0)
        freq_energy = self.ema_freq_energy.expand(B, -1)
        mask, z_meta, cutoff, rolloff = self.meta_gen(
            freq_energy, t_norm, budget=budget,
            cutoff_override=cutoff_override,
            rolloff_override=rolloff_override,
            window_type_override=window_type_override,
        )

        x = self.in_proj((y_t * mask).unsqueeze(-1)) + self.freq_pos
        cond = self.cond_proj(torch.cat([self.time_emb(t_norm), z_meta], dim=-1))

        active_ratios, flops_ratios = [], []
        for blk in self.blocks:
            x, ar, fr = blk(x, cond, mask, prune_threshold=prune_threshold)
            active_ratios.append(ar)
            flops_ratios.append(fr)

        eps_hat = self.out_proj(self.out_norm(x)).squeeze(-1)
        stats = {
            "active_token_ratio": sum(active_ratios) / len(active_ratios),
            "attn_flops_ratio": sum(flops_ratios) / len(flops_ratios),
            "mean_cutoff": float(cutoff.mean().item()),
            "mean_rolloff": float(rolloff.mean().item()),
        }
        return eps_hat, stats

    def training_loss(
        self,
        x_0: torch.Tensor,
        t_norm: Optional[torch.Tensor] = None,
        budget: Optional[torch.Tensor] = None,
        update_ema: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        B = x_0.size(0)
        device, dtype = x_0.device, x_0.dtype

        y_0 = self.dct(x_0)
        if update_ema:
            self.update_stream_stats(y_0.detach())

        if t_norm is None:
            t_norm = torch.rand(B, 1, device=device, dtype=dtype)
        if budget is None:
            budget = torch.full((B, 1), self.cfg.budget, device=device, dtype=dtype)

        freq_energy = self.ema_freq_energy.expand(B, -1)
        mask, _, _, _ = self.meta_gen(freq_energy, t_norm, budget=budget)

        # 周波数帯域ごとの拡散スケジュール ᾱ_{t,k}
        alpha_bar_tk = compute_band_alpha_bar(
            t_norm, self.k_grid,
            schedule_type=self.cfg.schedule_type,
            freq_gamma=self.cfg.freq_gamma,
        ) * mask

        eps = torch.randn_like(y_0)
        y_t = torch.sqrt(alpha_bar_tk + 1e-6) * y_0 + torch.sqrt(1.0 - alpha_bar_tk + 1e-6) * eps

        eps_hat, stats = self.predict_eps(y_t, t_norm, budget=budget)

        # 低周波重視重み w_k = 1 / (1 + alpha * k)
        w_k = 1.0 / (1.0 + self.cfg.freq_loss_alpha * self.k_grid)
        mse = (((eps - eps_hat) ** 2) * w_k * mask).mean()
        flops_pen = self.cfg.flops_lambda * mask.mean()
        loss = mse + flops_pen

        stats["mse"] = float(mse.item())
        stats["flops_pen"] = float(flops_pen.item())
        stats["loss"] = float(loss.item())
        return loss, stats

    @torch.no_grad()
    def sample(
        self,
        batch_size: int = 1,
        steps: int = 20,
        budget: Optional[float] = None,
        cutoff_override: Optional[float] = None,
        rolloff_override: Optional[float] = None,
        window_type_override: Optional[WindowType] = None,
        device: Optional[torch.device] = None,
    ) -> Tuple[torch.Tensor, List[Dict[str, float]]]:
        """逆拡散サンプリング（周波数帯域ごとの枝刈りログ付き）"""
        device = device or next(self.parameters()).device
        y = torch.randn(batch_size, self.cfg.num_freqs, device=device)
        b_val = self.cfg.budget if budget is None else budget
        b_tensor = torch.full((batch_size, 1), b_val, device=device)

        logs: List[Dict[str, float]] = []
        ts = torch.linspace(1.0, 1.0 / steps, steps, device=device)

        for i, t_scalar in enumerate(ts):
            t_norm = torch.full((batch_size, 1), float(t_scalar), device=device)
            t_prev = torch.full((batch_size, 1), float(ts[i + 1]) if i + 1 < steps else 0.0, device=device)

            ab_t = compute_band_alpha_bar(t_norm, self.k_grid, self.cfg.schedule_type, self.cfg.freq_gamma)
            ab_prev = compute_band_alpha_bar(t_prev, self.k_grid, self.cfg.schedule_type, self.cfg.freq_gamma)

            eps_hat, stats = self.predict_eps(
                y, t_norm, budget=b_tensor,
                cutoff_override=cutoff_override,
                rolloff_override=rolloff_override,
                window_type_override=window_type_override,
            )
            stats["t"] = float(t_scalar)
            logs.append(stats)

            # DDIM風の決定論的更新（高速・安定）
            y0_hat = (y - torch.sqrt(1.0 - ab_t + 1e-6) * eps_hat) / torch.sqrt(ab_t + 1e-6)
            y = torch.sqrt(ab_prev) * y0_hat + torch.sqrt(1.0 - ab_prev + 1e-6) * eps_hat

        x_gen = self.dct.inverse(y)
        return x_gen, logs


def doit(
    epochs: int = 16,
    lr: float = 2e-3,
    batch_size: int = 16,
    sample_steps: int = 25,
) -> Tuple[DualSpectralDiffusionModel, torch.Tensor, torch.Tensor, Dict[str, float]]:
    torch.manual_seed(0)
    cfg = BandDiffusionConfig(
        num_freqs=1024, #32
        token_dim=64,
        num_layers=8,
        num_heads=4,
        window_type="raised_cosine",
        cutoff_ratio=0.9, # cutoff_ratio=0.65,
        rolloff_width=0.1, # rolloff_width=0.20,
        schedule_type="cosine", #"low_freq_preserve",
        freq_gamma=1.5,
        budget=0.60,
        prune_threshold=0.05,
        flops_lambda=0.002,
    )
    def _ascii_wave(vec: torch.Tensor, width: int = 48) -> str:
        chars = " .:-=+*#%@"
        v = vec.detach().cpu().numpy()
        vmin, vmax = float(v.min()), float(v.max())
        span = max(vmax - vmin, 1e-8)
        sampled = [v[int(i * len(v) / width)] for i in range(width)]
        return "".join(chars[min(len(chars) - 1, int((val - vmin) / span * (len(chars) - 1)))] for val in sampled)


    def evaluate_diff(x_ref: torch.Tensor, x_gen: torch.Tensor, dct: DataDCT1D) -> Dict[str, float]:
        """入力 x_ref と生成結果 x_gen の差分指標を算出"""
        diff = x_gen - x_ref
        mse = float((diff ** 2).mean().item())
        rmse = math.sqrt(mse)
        mae = float(diff.abs().mean().item())
        max_err = float(diff.abs().max().item())

        ref_flat = x_ref.reshape(-1)
        gen_flat = x_gen.reshape(-1)
        cos_sim = float(F.cosine_similarity(ref_flat.unsqueeze(0), gen_flat.unsqueeze(0)).item())

        y_ref = dct(x_ref)
        y_gen = dct(x_gen)
        spec_mse = float(((y_ref - y_gen) ** 2).mean().item())
        return {
            "mse": mse,
            "rmse": rmse,
            "mae": mae,
            "max_err": max_err,
            "cos_sim": cos_sim,
            "spec_mse": spec_mse,
        }
    model = DualSpectralDiffusionModel(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    grid = torch.linspace(0, 2 * math.pi, cfg.num_freqs)
    base_signal = torch.sin(grid) + 0.25 * torch.cos(3 * grid)
    x_train = base_signal.unsqueeze(0).repeat(batch_size, 1)

    # 学習前のサンプリング比較用
    x_init_gen, _ = model.sample(batch_size=1, steps=sample_steps, budget=cfg.budget)
    init_metrics = evaluate_diff(base_signal.unsqueeze(0), x_init_gen, model.dct)

    print(f"=== 学習開始 (epochs={epochs}, lr={lr}, budget={cfg.budget}) ===")
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        loss, stats = model.training_loss(x_train)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if epoch == 1 or epoch % 100 == 0 or epoch == epochs:
            print(
                f"[Epoch {epoch:4d}/{epochs}] "
                f"Loss={stats['loss']:.4f} MSE={stats['mse']:.4f} "
                f"Active={stats['active_token_ratio']*100:.1f}% "
                f"FLOPs={stats['attn_flops_ratio']*100:.1f}%"
            )

    # 学習後のサンプリング
    x_gen, logs = model.sample(batch_size=1, steps=sample_steps, budget=cfg.budget)
    avg_flops = sum(l["attn_flops_ratio"] for l in logs) / len(logs)
    metrics = evaluate_diff(base_signal.unsqueeze(0), x_gen, model.dct)

    print("=== 入力 (x_0) とサンプリング結果 (x_gen) の表示 ===")
    x0_vals = [round(float(v), 3) for v in base_signal[:8]]
    xg_vals = [round(float(v), 3) for v in x_gen[0, :8]]
    print(f"x_0   [:8] = {x0_vals}")
    print(f"x_gen [:8] = {xg_vals}")
    print(f"x_0   wave = {_ascii_wave(base_signal)}")
    print(f"x_gen wave = {_ascii_wave(x_gen[0])}")

    print("=== 差分評価 (学習前 -> 学習後) ===")
    print(f"MSE      : {init_metrics['mse']:.5f} -> {metrics['mse']:.5f}")
    print(f"RMSE     : {init_metrics['rmse']:.5f} -> {metrics['rmse']:.5f}")
    print(f"MAE      : {init_metrics['mae']:.5f} -> {metrics['mae']:.5f}")
    print(f"MaxErr   : {init_metrics['max_err']:.5f} -> {metrics['max_err']:.5f}")
    print(f"CosSim   : {init_metrics['cos_sim']:.5f} -> {metrics['cos_sim']:.5f}")
    print(f"SpecMSE  : {init_metrics['spec_mse']:.5f} -> {metrics['spec_mse']:.5f}")
    print(f"Mean Attn FLOPs Ratio: {avg_flops*100:.1f}%")

    return model, base_signal, x_gen, metrics
    
    
if __name__ == "__main__":
    doit()
