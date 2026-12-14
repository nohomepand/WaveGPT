import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# ==========================================
# 1. GPU高速動作する 1次元DCT
# ==========================================
def dct_1d(x):
    """最後の次元に対してType-II DCTを高速実行"""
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
# 2. ブロック巡回行列 ＋ 動的窓関数レイヤー (チャネル混合)
# ==========================================
class BlockCirculantSpectralMLP(nn.Module):
    """
    周波数領域のまま「ブロック単位のチャネル混合」と「動的窓関数(非線形性)」を行う層
    """

    def __init__(self, comp_dim, num_blocks=4):
        super().__init__()
        assert comp_dim % num_blocks == 0, "comp_dimはnum_blocksで割り切れる必要があります"
        self.num_blocks = num_blocks
        self.block_size = comp_dim // num_blocks

        # ① ブロック巡回行列の重み (num_blocks x num_blocks x block_size)
        # ブロック間は全結合、ブロック内は巡回行列(要素積)で計算量を大幅削減
        self.block_weights = nn.Parameter(
            torch.randn(num_blocks, num_blocks, self.block_size) * 0.02
        )
        self.bias = nn.Parameter(torch.zeros(num_blocks, self.block_size))

        # ② 動的窓関数（Spectral Gating）
        # 入力スペクトルから周波数ごとの通過ゲート(0~1)を動的生成
        self.window_gate = nn.Sequential(
            nn.Linear(comp_dim, comp_dim // 2),
            nn.SiLU(),
            nn.Linear(comp_dim // 2, comp_dim),
            nn.Sigmoid(),
        )

    def forward(self, x):
        # x: (Batch, Seq_Len, comp_dim)
        B, S, D = x.shape

        # ブロックに分割: (Batch, Seq_Len, num_blocks, block_size)
        x_blocks = x.view(B, S, self.num_blocks, self.block_size)

        # アインシュタイン縮約記法で「ブロック間の線形結合 ＋ ブロック内の要素積」を一発計算
        out_blocks = (
            torch.einsum("bsih,ioh->bsoh", x_blocks, self.block_weights) + self.bias
        )
        out = out_blocks.reshape(B, S, D)

        # 動的窓関数を掛けて非線形性を付与（空間領域には戻さない）
        window = self.window_gate(out)
        return out * window


# ==========================================
# 3. Attention代替：Causal周波数トークンミキサー (GPT風自己回帰対応)
# ==========================================
class CausalSpectralTokenMixer(nn.Module):
    """
    Self-Attentionの代わりに、周波数領域のまま「過去トークンの情報」を混合する層
    """

    def __init__(self, comp_dim, max_seq_len=64):
        super().__init__()
        # 周波数ごとの時間減衰率（学習可能な減衰係数）
        self.decay = nn.Parameter(torch.randn(comp_dim) * 0.1)
        # 周波数ごとの重み付け
        self.freq_proj = nn.Parameter(torch.randn(comp_dim) * 0.02)

    def forward(self, x):
        # x: (Batch, Seq_Len, comp_dim)
        B, S, D = x.shape

        # 自己回帰（Causal）マスク付きの減衰行列を作成（未来のトークンを見ない）
        pos = torch.arange(S, device=x.device).unsqueeze(1)
        dist = pos - pos.T  # (S, S)
        mask = (dist >= 0).float()

        # 距離に応じた減衰重み (Seq_Len, Seq_Len, comp_dim)
        decay_rates = torch.sigmoid(self.decay)  # 0~1の減衰率
        # 過去のトークンほど指数的に減衰して混ざる（状態空間モデル/Linear Attention的挙動）
        attn_weights = (
            decay_rates.view(1, 1, D) ** dist.clamp(min=0).unsqueeze(-1)
        ) * mask.unsqueeze(-1)

        # 周波数領域のままトークン方向へ混合
        mixed = torch.einsum("ijd,bjd->bid", attn_weights, x)
        return mixed * self.freq_proj


# ==========================================
# 4. オール周波数GPT風ブロック ＆ 全体モデル
# ==========================================
class SpectralGPTBlock(nn.Module):

    def __init__(self, comp_dim, num_blocks=4):
        super().__init__()
        self.norm1 = nn.LayerNorm(comp_dim)
        self.token_mixer = CausalSpectralTokenMixer(comp_dim)
        self.norm2 = nn.LayerNorm(comp_dim)
        self.channel_mlp = BlockCirculantSpectralMLP(comp_dim, num_blocks)

    def forward(self, x):
        # 残差接続付きで周波数空間のまま通過
        x = x + self.token_mixer(self.norm1(x))
        x = x + self.channel_mlp(self.norm2(x))
        return x


class SpectralCompressedGPT(nn.Module):

    def __init__(
        self,
        patch_dim=49,
        embed_dim=128,
        compression_ratio=0.5,
        num_layers=3,
        num_classes=10,
    ):
        super().__init__()
        self.comp_dim = int(embed_dim * compression_ratio)

        # パッチ埋め込み（ここまでは標準的な入力投影）
        self.patch_proj = nn.Linear(patch_dim, embed_dim)

        # 周波数空間でのGPTブロック群
        self.blocks = nn.ModuleList(
            [SpectralGPTBlock(self.comp_dim, num_blocks=4) for _ in range(num_layers)]
        )

        self.norm_out = nn.LayerNorm(self.comp_dim)
        self.head = nn.Linear(self.comp_dim, num_classes)

    def forward(self, img):
        # img: (Batch, 1, 28, 28) -> 7x7のパッチ16個に分割 (Batch, 16, 49)
        B = img.shape[0]
        patches = img.unfold(2, 7, 7).unfold(3, 7, 7).contiguous().view(B, 16, 49)

        # 埋め込み空間へ投影
        x = self.patch_proj(patches)  # (Batch, 16, embed_dim)

        # 【ここでDCT変換＆圧縮】以降、最後まで一度も空間領域に戻らない！
        x_freq = dct_1d(x)[..., : self.comp_dim]  # (Batch, 16, comp_dim)

        # GPTブロックを通過
        for block in self.blocks:
            x_freq = block(x_freq)

        # 最後のトークン（または平均）から周波数特徴量のまま分類
        out_freq = self.norm_out(x_freq[:, -1, :])
        return self.head(out_freq)


# ==========================================
# 5. MNISTでの実学習・精度検証スクリプト (GPGPU)
# ==========================================
def train_and_evaluate():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"実行デバイス: {device}")

    # MNISTデータセットの準備
    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
    )
    train_dataset = datasets.MNIST(
        "./data", train=True, download=True, transform=transform
    )
    test_dataset = datasets.MNIST("./data", train=False, transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False)

    # モデル初期化（埋め込み128次元をDCTで64次元に50%圧縮）
    model = SpectralCompressedGPT(
        patch_dim=49,
        embed_dim=128,
        compression_ratio=0.5,
        num_layers=3,
        num_classes=10,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(
        f"圧縮後の周波数次元: {model.comp_dim} | 総パラメータ数: {total_params:,} 個"
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    criterion = nn.CrossEntropyLoss()

    # 3エポックの高速学習テスト
    for epoch in range(1, 4):
        model.train()
        start_time = time.time()
        total_loss = 0
        for data, target in train_loader:
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        # テスト精度検証
        model.eval()
        correct = 0
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(device), target.to(device)
                output = model(data)
                pred = output.argmax(dim=1, keepdim=True)
                correct += pred.eq(target.view_as(pred)).sum().item()

        acc = 100.0 * correct / len(test_dataset)
        elapsed = time.time() - start_time
        print(
            f"Epoch {epoch} | Loss: {total_loss/len(train_loader):.4f} | Test Acc: {acc:.2f}% | Time: {elapsed:.2f}s"
        )


if __name__ == "__main__":
    train_and_evaluate()
