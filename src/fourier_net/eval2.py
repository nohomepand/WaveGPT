import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

# ==========================================
# 0. 簡易テキストデータと文字レベルトークナイザー
# ==========================================
SAMPLE_TEXT = (
    """
To be, or not to be, that is the question:
Whether 'tis nobler in the mind to suffer
The slings and arrows of outrageous fortune,
Or to take arms against a sea of troubles
And by opposing end them. To die—to sleep,
No more; and by a sleep to say we end
The heart-ache and the thousand natural shocks
That flesh is heir to: 'tis a consummation
Devoutly to be wish'd. To die, to sleep;
To sleep, perchance to dream—ay, there's the rub:
"""
    * 40
)  # 学習用にデータを増幅


class CharTokenizer:

    def __init__(self, text):
        chars = sorted(list(set(text)))
        self.vocab_size = len(chars)
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for i, ch in enumerate(chars)}

    def encode(self, s):
        return [self.stoi[c] for c in s]

    def decode(self, l):
        return "".join([self.itos[i] for i in l])


def dct_1d(x):
    """事前圧縮用のType-II DCT"""
    N = x.shape[-1]
    v = torch.cat([x[..., ::2], x[..., 1::2].flip(dims=[-1])], dim=-1)
    Vc = torch.fft.fft(v, dim=-1)
    k = torch.arange(N, device=x.device, dtype=x.dtype)
    W_r = torch.cos(-torch.pi * k / (2 * N))
    W_i = torch.sin(-torch.pi * k / (2 * N))
    V = Vc.real * W_r - Vc.imag * W_i
    V[..., 0] /= torch.sqrt(torch.tensor(N, device=x.device, dtype=x.dtype))
    V[..., 1:] *= torch.sqrt(torch.tensor(2.0 / N, device=x.device, dtype=x.dtype))
    return V


# ==========================================
# 1. 【提案手法】オール周波数圧縮GPT (SpectralCompressedLM)
# ==========================================
class FastSpectralBlock(nn.Module):

    def __init__(self, comp_dim, num_blocks=4):
        super().__init__()
        self.num_blocks = num_blocks
        self.block_size = comp_dim // num_blocks

        # LayerNormを省略し、学習可能な周波数ゲイン（スケーリング）のみ配置
        self.gain1 = nn.Parameter(torch.ones(comp_dim))
        self.gain2 = nn.Parameter(torch.ones(comp_dim))

        # ① Causalトークンミキサー（Attention代替）
        self.decay = nn.Parameter(torch.randn(comp_dim) * 0.1)
        self.token_scale = nn.Parameter(torch.ones(comp_dim) * 0.5)

        # ② ブロック巡回行列（MLP代替）
        self.block_weights = nn.Parameter(
            torch.randn(num_blocks, num_blocks, self.block_size) * 0.05
        )
        self.bias = nn.Parameter(torch.zeros(num_blocks, self.block_size))

        # ③ 動的窓関数（活性化関数代替）
        self.window_proj = nn.Linear(comp_dim, comp_dim)

    def forward(self, x):
        B, S, D = x.shape

        # --- トークン混合（Causal周波数減衰） ---
        h = x * self.gain1
        pos = torch.arange(S, device=x.device).unsqueeze(1)
        dist = pos - pos.T
        mask = (dist >= 0).float()
        decay_rates = torch.sigmoid(self.decay)
        weights = (
            decay_rates.view(1, 1, D) ** dist.clamp(min=0).unsqueeze(-1)
        ) * mask.unsqueeze(-1)
        x = x + torch.einsum("ijd,bjd->bid", weights, h) * self.token_scale

        # --- チャネル混合（ブロック巡回行列 ＋ 動的窓関数） ---
        h = x * self.gain2
        h_blocks = h.view(B, S, self.num_blocks, self.block_size)
        out = (
            torch.einsum("bsih,ioh->bsoh", h_blocks, self.block_weights) + self.bias
        ).reshape(B, S, D)

        # 動的窓関数（Sigmoidゲート）で非線形性を付与
        window = torch.sigmoid(self.window_proj(out))
        return x + out * window


class SpectralCompressedLM(nn.Module):

    def __init__(
        self,
        vocab_size,
        embed_dim=256,
        compression_ratio=0.5,
        num_layers=4,
        max_len=128,
    ):
        super().__init__()
        self.comp_dim = int(embed_dim * compression_ratio)

        # 【高速化】Embeddingテーブルを初期化時にDCT変換・圧縮した状態で保持！
        # これにより推論時のDCT変換コストが完全にゼロになる
        raw_embed = torch.randn(vocab_size, embed_dim) * 0.1
        compressed_embed = dct_1d(raw_embed)[..., : self.comp_dim].clone()
        self.freq_embed = nn.Parameter(compressed_embed)

        raw_pos = torch.randn(max_len, embed_dim) * 0.05
        compressed_pos = dct_1d(raw_pos)[..., : self.comp_dim].clone()
        self.freq_pos_embed = nn.Parameter(compressed_pos)

        self.blocks = nn.ModuleList(
            [FastSpectralBlock(self.comp_dim, num_blocks=4) for _ in range(num_layers)]
        )
        self.lm_head = nn.Linear(self.comp_dim, vocab_size, bias=False)

    def forward(self, idx):
        B, S = idx.shape
        # 圧縮された周波数Embeddingを直接ルックアップ（DCT不要）
        x_freq = self.freq_embed[idx] + self.freq_pos_embed[:S].unsqueeze(0)

        for block in self.blocks:
            x_freq = block(x_freq)

        return self.lm_head(x_freq)


# ==========================================
# 2. 【比較対象】標準的なGPT風Transformer (StandardLM)
# ==========================================
class StandardGPTBlock(nn.Module):

    def __init__(self, embed_dim, num_heads=4):
        super().__init__()
        self.ln1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.ln2 = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Linear(embed_dim * 4, embed_dim),
        )

    def forward(self, x):
        S = x.shape[1]
        causal_mask = torch.triu(
            torch.ones(S, S, device=x.device) * float("-inf"), diagonal=1
        )
        h = self.ln1(x)
        attn_out, _ = self.attn(h, h, h, attn_mask=causal_mask, is_causal=True)
        x = x + attn_out
        x = x + self.mlp(self.ln2(x))
        return x


class StandardLM(nn.Module):

    def __init__(self, vocab_size, embed_dim=256, num_layers=4, max_len=128):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim)
        self.pos_embed = nn.Embedding(max_len, embed_dim)
        self.blocks = nn.ModuleList(
            [StandardGPTBlock(embed_dim, num_heads=4) for _ in range(num_layers)]
        )
        self.ln_f = nn.LayerNorm(embed_dim)
        self.lm_head = nn.Linear(embed_dim, vocab_size, bias=False)

    def forward(self, idx):
        B, S = idx.shape
        pos = torch.arange(S, device=idx.device).unsqueeze(0)
        x = self.embed(idx) + self.pos_embed(pos)
        for block in self.blocks:
            x = block(x)
        return self.lm_head(self.ln_f(x))


# ==========================================
# 3. 学習・テキスト生成・ベンチマーク比較実行
# ==========================================
def benchmark():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== ベンチマーク環境: {device} ===")

    tokenizer = CharTokenizer(SAMPLE_TEXT)
    data = torch.tensor(tokenizer.encode(SAMPLE_TEXT), dtype=torch.long)

    seq_len = 64
    batch_size = 64
    embed_dim = 256
    num_layers = 4

    def get_batch():
        ix = torch.randint(len(data) - seq_len, (batch_size,))
        x = torch.stack([data[i : i + seq_len] for i in ix]).to(device)
        y = torch.stack([data[i + 1 : i + seq_len + 1] for i in ix]).to(device)
        return x, y

    models = {
        # "標準Transformer (GPT)": StandardLM(
        #     tokenizer.vocab_size, embed_dim, num_layers
        # ).to(device),
        "提案: 周波数圧縮LM (50%圧縮)": SpectralCompressedLM(
            tokenizer.vocab_size, embed_dim, 0.5, num_layers
        ).to(device),
    }

    for name, model in models.items():
        print(f"\n--- {name} ---")
        params = sum(p.numel() for p in model.parameters())
        print(
            f"総パラメータ数: {params:,} 個 (約 {params * 4 / 1024:.1f} KB [FP32])"
        )

        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)

        # 学習ループ (300ステップ)
        model.train()
        t0 = time.time()
        for step in range(300):
            xb, yb = get_batch()
            logits = model(xb)
            loss = F.cross_entropy(logits.view(-1, tokenizer.vocab_size), yb.view(-1))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        train_time = time.time() - t0
        print(
            f"学習完了 (300 steps): 最終Loss = {loss.item():.4f} | 所要時間 = {train_time:.2f}秒"
        )

        # 推論速度ベンチマーク (1000回連続推論)
        model.eval()
        xb, _ = get_batch()
        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

        t0 = time.time()
        with torch.no_grad():
            for _ in range(500):
                _ = model(xb)
        if device.type == "cuda":
            torch.cuda.synchronize()
            max_mem = torch.cuda.max_memory_allocated() / (1024**2)
            mem_str = f"ピークVRAM: {max_mem:.2f} MB"
        else:
            mem_str = "VRAM計測はCUDA環境のみ"
        infer_time = time.time() - t0
        print(f"推論速度 (500 batches): {infer_time:.3f}秒 | {mem_str}")

        # 実際にテキスト生成テスト ("To be" の続きを生成)
        prompt = torch.tensor([tokenizer.encode("To be")], device=device)
        with torch.no_grad():
            for _ in range(100):
                logits = model(prompt[:, -seq_len:])
                next_token = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
                prompt = torch.cat([prompt, next_token], dim=1)
        print(f"生成テキスト: {repr(tokenizer.decode(prompt[0].tolist()))}")


if __name__ == "__main__":
    benchmark()
