import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _daubechies_coeffs(wavelet: str = "haar") -> Tuple[torch.Tensor, torch.Tensor]:
    """
    直交ウェーブレットの分解用ローパス(h_lo)とハイパス(h_hi)フィルタ係数を返す。
    対応: 'haar', 'db2' (Daubechies-4 tap)
    """
    name = wavelet.lower()
    if name == "haar":
        s2 = math.sqrt(2.0)
        h_lo = torch.tensor([1.0 / s2, 1.0 / s2], dtype=torch.float32)
        h_hi = torch.tensor([1.0 / s2, -1.0 / s2], dtype=torch.float32)
        return h_lo, h_hi

    if name in ("db2", "daubechies2"):
        # Daubechies 2 vanishing moments (4 taps)
        denom = 4.0 * math.sqrt(2.0)
        c0 = (1.0 + math.sqrt(3.0)) / denom
        c1 = (3.0 + math.sqrt(3.0)) / denom
        c2 = (3.0 - math.sqrt(3.0)) / denom
        c3 = (1.0 - math.sqrt(3.0)) / denom
        h_lo = torch.tensor([c0, c1, c2, c3], dtype=torch.float32)
        # 直交ハイパスフィルタ（反転＋交互符号）
        h_hi = torch.tensor([c3, -c2, c1, -c0], dtype=torch.float32)
        return h_lo, h_hi

    raise ValueError(f"Unsupported wavelet '{wavelet}'. Use 'haar' or 'db2'.")


def build_orthogonal_dwt_matrix(
    dim: int,
    levels: int = 2,
    wavelet: str = "haar",
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """
    次元 `dim` に対する直交 DWT 行列 W (形状: [dim, dim]) を構築する。
    y = x @ W.T により、1Dベクトル x (..., dim) を多重解像度ウェーブレット係数へ変換する。
    出力係数は [cA_L, cD_L, cD_{L-1}, ..., cD_1] の順（近似係数を先頭に配置）。
    """
    if dim <= 0 or (dim & (dim - 1)) != 0:
        raise ValueError(
            f"dim must be a positive power of 2 for clean dyadic DWT, got {dim}."
        )
    max_levels = int(math.log2(dim))
    if levels < 1 or levels > max_levels:
        raise ValueError(
            f"levels must be between 1 and {max_levels} for dim={dim}, got {levels}."
        )

    h_lo, h_hi = _daubechies_coeffs(wavelet)
    tap = h_lo.numel()

    # 単位行列からスタートし、上位レベルから順に部分空間を分解
    full_mat = torch.eye(dim, dtype=torch.float64)
    h_lo64 = h_lo.to(torch.float64)
    h_hi64 = h_hi.to(torch.float64)

    detail_blocks = []
    current_approx = full_mat  # [curr_dim, dim]

    for _ in range(levels):
        curr_dim = current_approx.shape[0]
        if curr_dim < 2 or curr_dim % 2 != 0:
            break

        # 巡回境界条件で1段のフィルタリング＆ストライド2間引き行列を構築
        step_mat = torch.zeros((curr_dim, curr_dim), dtype=torch.float64)
        half = curr_dim // 2

        for k in range(half):
            center = 2 * k
            for t in range(tap):
                idx = (center + t) % curr_dim
                step_mat[k, idx] += h_lo64[t]
                step_mat[half + k, idx] += h_hi64[t]

        transformed = step_mat @ current_approx
        approx_next = transformed[:half, :]
        detail_curr = transformed[half:, :]
        detail_blocks.append(detail_curr)
        current_approx = approx_next

    # [cA_L, cD_L, cD_{L-1}, ..., cD_1] の順に結合
    ordered_blocks = [current_approx] + list(reversed(detail_blocks))
    dwt_matrix = torch.cat(ordered_blocks, dim=0).to(device=device, dtype=dtype)
    return dwt_matrix


class MultiScaleDecaySSM(nn.Module):
    """
    系列方向はマルチスケール指数減衰、チャネル（ウェーブレット係数）方向はそのまま保持するSSM。
    学習時: 因果減衰行列による並列計算
    推論時: 状態 S_t = gamma * S_{t-1} + x_t による O(1) 再帰更新
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 4,
        gamma_min: float = 0.52,
        gamma_max: float = 0.982,
    ):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads}).")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        # 対数空間で減衰率 gamma をヘッドごとに分配（短期〜長期記憶）
        gammas = torch.logspace(
            math.log10(gamma_min), math.log10(gamma_max), steps=num_heads
        )
        self.register_buffer("gamma", gammas.view(1, num_heads, 1, 1))

        self.in_proj = nn.Linear(dim, dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.gain = nn.Parameter(torch.ones(1, 1, dim))

    def forward_parallel(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, S, D]
        bsz, seq_len, _ = x.shape
        u = self.in_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim)
        u = u.permute(0, 2, 1, 3)  # [B, H, S, Hd]

        # 因果減衰行列 M[i, j] = gamma^(i - j) for i >= j, else 0
        idx = torch.arange(seq_len, device=x.device)
        diff = idx.unsqueeze(1) - idx.unsqueeze(0)  # [S, S], diff[i, j] = i - j
        causal_mask = (diff >= 0).to(dtype=x.dtype, device=x.device).unsqueeze(0).unsqueeze(0)
        exponent = diff.clamp(min=0).to(dtype=x.dtype, device=x.device).unsqueeze(0).unsqueeze(0)

        # gamma: [1, H, 1, 1] -> [1, H, S, S]
        decay_matrix = (self.gamma ** exponent) * causal_mask
        out = torch.matmul(decay_matrix, u)  # [B, H, S, Hd]
        out = out.permute(0, 2, 1, 3).contiguous().view(bsz, seq_len, self.dim)
        return self.out_proj(out) * self.gain

    def forward_recurrent(
        self, x_t: torch.Tensor, state: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # x_t: [B, 1, D] or [B, D]
        squeeze_seq = False
        if x_t.dim() == 2:
            x_t = x_t.unsqueeze(1)
            squeeze_seq = True

        bsz = x_t.shape[0]
        u_t = self.in_proj(x_t[:, 0, :]).view(bsz, self.num_heads, 1, self.head_dim)

        if state is None:
            state = torch.zeros(
                bsz, self.num_heads, 1, self.head_dim,
                device=x_t.device, dtype=x_t.dtype,
            )
        else:
            state = self.gamma * state + u_t

        # 初期ステップ state がゼロのままなら u_t を反映
        if torch.count_nonzero(state) == 0:
            state = u_t

        y_t = state.contiguous().view(bsz, 1, self.dim)
        y_t = self.out_proj(y_t) * self.gain
        if squeeze_seq:
            y_t = y_t.squeeze(1)
        return y_t, state


class WaveletBlockCirculantGatedMLP(nn.Module):
    """
    ウェーブレット領域向けのチャネル混合＋動的窓関数（自己ゲーティング）。
    LayerNorm を使わず、スケーリング係数 gain で安定化する。
    """

    def __init__(self, dim: int, num_blocks: int = 4):
        super().__init__()
        if dim % num_blocks != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_blocks ({num_blocks}).")
        self.dim = dim
        self.num_blocks = num_blocks
        self.block_dim = dim // num_blocks

        # ブロック間混合（低コスト線形）＋ブロック内係数重み（巡回畳み込み相当の要素積）
        self.inter_block = nn.Linear(num_blocks, num_blocks, bias=False)
        self.intra_weight = nn.Parameter(torch.ones(1, 1, num_blocks, self.block_dim))

        # 動的窓関数（ウェーブレット係数自身から 0..1 ゲートを生成）
        self.dynamic_window = nn.Linear(dim, dim, bias=True)
        self.gain = nn.Parameter(torch.ones(1, 1, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, D] or [B, S, D]
        squeeze_seq = x.dim() == 2
        if squeeze_seq:
            x = x.unsqueeze(1)
        elif x.dim() != 3:
            raise ValueError(f"x must have shape [B, D] or [B, S, D], got {tuple(x.shape)}.")

        bsz, seq_len, _ = x.shape
        blocks = x.view(bsz, seq_len, self.num_blocks, self.block_dim)

        # ブロック平均を経由したブロック間結合 [B, S, H]
        block_summary = blocks.mean(dim=-1)
        mixed_summary = self.inter_block(block_summary).unsqueeze(-1)  # [B, S, H, 1]

        # ブロック内係数スケーリング＋ブロック間情報の加算
        coeff_out = blocks * self.intra_weight + mixed_summary
        coeff_out = coeff_out.contiguous().view(bsz, seq_len, self.dim)

        # 動的窓関数（0.0〜1.0 の自己ゲート）
        gate = torch.sigmoid(self.dynamic_window(coeff_out))
        output = (coeff_out * gate) * self.gain
        return output.squeeze(1) if squeeze_seq else output


class WaveletCompressedGPTBlock(nn.Module):
    def __init__(self, comp_dim: int, num_heads: int = 4, num_blocks: int = 4):
        super().__init__()
        self.ssm = MultiScaleDecaySSM(dim=comp_dim, num_heads=num_heads)
        self.mlp = WaveletBlockCirculantGatedMLP(dim=comp_dim, num_blocks=num_blocks)

    def forward_parallel(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.ssm.forward_parallel(x)
        x = x + self.mlp(x)
        return x

    def forward_recurrent(
        self, x_t: torch.Tensor, state: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        ssm_out, next_state = self.ssm.forward_recurrent(x_t, state)
        h = x_t + ssm_out
        h = h + self.mlp(h)
        return h, next_state


class WaveletCompressedLM(nn.Module):
    """
    ウェーブレット領域・超軽量GPTたたき台。
    事前学習済み埋め込み行列 [Vocab, src_embed_dim] を受け取り、
    DWTで圧縮したウェーブレット係数空間で推論・学習を行う。
    """

    def __init__(
        self,
        pretrained_embedding: torch.Tensor,
        comp_dim: int = 128,
        dwt_levels: int = 2,
        wavelet: str = "haar",
        num_layers: int = 2,
        num_heads: int = 4,
        num_blocks: int = 4,
        svd_rank: int = 64,
    ):
        super().__init__()
        vocab_size, src_dim = pretrained_embedding.shape
        if src_dim & (src_dim - 1) != 0:
            raise ValueError(
                f"pretrained_embedding dim ({src_dim}) must be a power of 2 for this prototype."
            )
        if comp_dim > src_dim:
            raise ValueError(f"comp_dim ({comp_dim}) cannot exceed src_dim ({src_dim}).")

        self.vocab_size = vocab_size
        self.src_dim = src_dim
        self.comp_dim = comp_dim

        # 1. 事前変換：埋め込み行列をDWT変換し、先頭 comp_dim 成分を切り出し
        dwt_mat = build_orthogonal_dwt_matrix(
            dim=src_dim,
            levels=dwt_levels,
            wavelet=wavelet,
            device=pretrained_embedding.device,
            dtype=torch.float32,
        )
        with torch.no_grad():
            emb32 = pretrained_embedding.to(torch.float32)
            # [V, src_dim] @ [src_dim, src_dim].T -> [V, src_dim]
            wavelet_emb = torch.matmul(emb32, dwt_mat.t())[:, :comp_dim].contiguous()

        self.wavelet_embed = nn.Embedding.from_pretrained(wavelet_emb, freeze=False)

        # 2. ウェーブレット領域ブロック群
        self.layers = nn.ModuleList(
            [
                WaveletCompressedGPTBlock(
                    comp_dim=comp_dim,
                    num_heads=num_heads,
                    num_blocks=num_blocks,
                )
                for _ in range(num_layers)
            ]
        )

        # 3. SVD低ランク分解による出力層（comp_dim -> rank -> Vocab）
        effective_rank = min(svd_rank, comp_dim, vocab_size)
        self.proj_down = nn.Linear(comp_dim, effective_rank, bias=False)
        self.proj_up = nn.Linear(effective_rank, vocab_size, bias=False)

        with torch.no_grad():
            # wavelet_emb: [V, comp_dim] の特異値分解から初期射影を蒸留
            _, s_vals, vt = torch.linalg.svd(wavelet_emb, full_matrices=False)
            v_top = vt[:effective_rank, :]  # [r, comp_dim]
            s_top = s_vals[:effective_rank]  # [r]
            # 近似: wavelet_emb ≈ U * diag(s) * V_top -> x @ V_top.T @ diag(s) @ U.T
            self.proj_down.weight.copy_(v_top)
            # proj_up.weight: [V, r]
            init_up = (wavelet_emb @ v_top.t()) / (s_top.unsqueeze(0) + 1e-6)
            self.proj_up.weight.copy_(init_up)

    def forward_parallel(self, input_ids: torch.Tensor) -> torch.Tensor:
        # input_ids: [B, S] -> logits: [B, S, V]
        h = self.wavelet_embed(input_ids)
        for layer in self.layers:
            h = layer.forward_parallel(h)
        hidden = self.proj_down(h)
        logits = self.proj_up(hidden)
        return logits

    def forward_recurrent_step(
        self,
        token_ids: torch.Tensor,
        states: Optional[list] = None,
    ) -> Tuple[torch.Tensor, list]:
        # token_ids: [B] -> logits: [B, V], next_states: list of [B, H, 1, Hd]
        h = self.wavelet_embed(token_ids)  # [B, comp_dim]
        if states is None:
            states = [None] * len(self.layers)

        next_states = []
        for idx, layer in enumerate(self.layers):
            h, st = layer.forward_recurrent(h, states[idx])
            next_states.append(st)

        logits = self.proj_up(self.proj_down(h))
        return logits, next_states


def runit():
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 仮の事前学習済み埋め込み（512次元は 2^9 なのでDWTと相性が良い）
    dummy_vocab = 1000
    dummy_src_dim = 512
    dummy_emb = torch.randn(dummy_vocab, dummy_src_dim, device=device)

    model = WaveletCompressedLM(
        pretrained_embedding=dummy_emb,
        comp_dim=128,     # 512 -> 128（4分の1に圧縮）
        dwt_levels=2,
        wavelet="haar",   # 'haar' または 'db2'
        num_layers=2,
        num_heads=4,
        num_blocks=4,
        svd_rank=64,
    ).to(device)

    # 学習時（並列）テスト
    input_ids = torch.randint(0, dummy_vocab, (2, 16), device=device)
    logits_par = model.forward_parallel(input_ids)
    print("Parallel logits shape:", logits_par.shape)

    # 推論時（O(1) 再帰ステップ）テスト
    states = None
    step_logits = None
    for t in range(16):
        step_logits, states = model.forward_recurrent_step(input_ids[:, t], states)
    print("Recurrent final logits shape:", step_logits.shape)
    max_diff = (logits_par[:, -1, :] - step_logits).abs().max().item()
    print("Max diff between parallel and recurrent last step:", f"{max_diff:.6e}")
