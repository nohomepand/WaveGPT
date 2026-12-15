import hashlib
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

# ==========================================
# 0. 文字レベルトークナイザーと日本語会話データセット
# ==========================================
UNKNOWN_TOKEN = "\0"
CONVERSATION_DATASET = "shi3z/Japanese_Wikipedia_Conversation"
CONVERSATION_FORMAT_VERSION = 1


class CharTokenizer:

    def __init__(self, text):
        chars = sorted(set(text) - {UNKNOWN_TOKEN}) + [UNKNOWN_TOKEN]
        self.vocab_size = len(chars)
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for i, ch in enumerate(chars)}

    def encode(self, s):
        unknown_id = self.stoi[UNKNOWN_TOKEN]
        return [self.stoi.get(c, unknown_id) for c in s]

    def decode(self, l):
        return "".join(
            self.itos[i] for i in l if self.itos[i] != UNKNOWN_TOKEN
        )


def load_japanese_conversations(max_conversations=500):
    if max_conversations < 1:
        raise ValueError("max_conversations must be at least 1")

    cache_root = (
        Path(__file__).resolve().parents[2]
        / "data"
        / "eval4_cache"
        / "conversations"
    )
    cache_root.mkdir(parents=True, exist_ok=True)
    dataset_key = CONVERSATION_DATASET.replace("/", "--")
    cache_path = cache_root / f"{dataset_key}-{max_conversations}.json"
    if cache_path.is_file():
        conversations = json.loads(cache_path.read_text(encoding="utf-8"))
        if not isinstance(conversations, list) or not conversations or not all(
            isinstance(text, str) and "アシスタント:" in text
            for text in conversations
        ):
            raise RuntimeError(f"Japanese conversation cache is invalid: {cache_path}")
        print(
            f"日本語会話データのキャッシュを読み込みました: "
            f"{len(conversations)} 会話"
        )
        return conversations

    from datasets import load_dataset

    print(
        f"Hugging Faceから日本語会話データを取得中 "
        f"({CONVERSATION_DATASET}, 最大{max_conversations}会話)..."
    )
    dataset = load_dataset(
        CONVERSATION_DATASET,
        split="train",
        streaming=True,
    )
    conversations = []
    for item in dataset:
        messages = item.get("conversations")
        if not isinstance(messages, list):
            continue
        lines = []
        for message in messages:
            if not isinstance(message, dict):
                continue
            role = message.get("from")
            value = message.get("value")
            if not isinstance(value, str) or not value.strip():
                continue
            if role == "human":
                lines.append(f"ユーザー: {value.strip()}")
            elif role == "gpt":
                lines.append(f"アシスタント: {value.strip()}")
        if not any(line.startswith("ユーザー: ") for line in lines):
            continue
        if not any(line.startswith("アシスタント: ") for line in lines):
            continue
        conversations.append("\n".join(lines) + "\n")
        if len(conversations) >= max_conversations:
            break

    if not conversations:
        raise RuntimeError(
            f"No usable conversations were downloaded from {CONVERSATION_DATASET}"
        )

    temporary_path = cache_path.with_suffix(".tmp")
    temporary_path.write_text(
        json.dumps(conversations, ensure_ascii=False),
        encoding="utf-8",
    )
    temporary_path.replace(cache_path)
    print(f"会話データを保存しました: {cache_path} ({len(conversations)} 会話)")
    return conversations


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
# 3. 学習・テキスト生成・ベンチマーク比較実行
# ==========================================
def train_model(model, data, device, should_continue, seq_len=64, batch_size=64):
    if data.numel() <= seq_len:
        raise ValueError("Training data must contain more tokens than seq_len")

    def get_batch():
        starts = torch.randint(data.numel() - seq_len, (batch_size,))
        inputs = torch.stack([data[i : i + seq_len] for i in starts]).to(device)
        targets = torch.stack(
            [data[i + 1 : i + seq_len + 1] for i in starts]
        ).to(device)
        return inputs, targets

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    steps_per_epoch = max(1, data.numel() // (seq_len * batch_size))
    epoch = 0

    while True:
        epoch += 1
        model.train()
        total_loss = 0.0
        for _ in range(steps_per_epoch):
            inputs, targets = get_batch()
            logits = model(inputs)
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        mean_loss = total_loss / steps_per_epoch
        print(f"epoch {epoch}: loss={mean_loss:.4f}")
        if not should_continue(epoch, mean_loss):
            return


def load_or_train_model(
    tokenizer,
    data,
    device,
    training_settings,
    embed_dim=256,
    compression_ratio=0.5,
    num_layers=4,
    max_len=128,
):
    dataset_hash = hashlib.sha256(data.numpy().tobytes()).hexdigest()
    metadata = {
        "dataset_sha256": dataset_hash,
        "model_version": 1,
        "dataset_name": CONVERSATION_DATASET,
        "conversation_format_version": CONVERSATION_FORMAT_VERSION,
        "vocab_size": tokenizer.vocab_size,
        "vocabulary": [
            tokenizer.itos[index] for index in range(tokenizer.vocab_size)
        ],
        "embed_dim": embed_dim,
        "compression_ratio": compression_ratio,
        "num_layers": num_layers,
        "max_len": max_len,
        "batch_size": 64,
        "seq_len": 64,
        "learning_rate": 1e-3,
        "training_settings": training_settings,
    }
    cache_key = hashlib.sha256(
        json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:20]
    cache_path = (
        Path(__file__).resolve().parents[2]
        / "data"
        / "eval4_cache"
        / cache_key
        / "model.pt"
    )

    model = SpectralCompressedLM(
        tokenizer.vocab_size,
        embed_dim,
        compression_ratio,
        num_layers,
        max_len,
    ).to(device)

    if cache_path.is_file():
        checkpoint = torch.load(
            cache_path,
            map_location=device,
            weights_only=True,
        )
        if checkpoint.get("metadata") != metadata:
            raise RuntimeError(f"Training cache metadata mismatch: {cache_path}")
        model.load_state_dict(checkpoint["state_dict"])
        print(f"同一の学習条件のキャッシュを読み込みました: {cache_path}")
        return model

    if cache_path.parent.exists() and any(cache_path.parent.iterdir()):
        raise RuntimeError(f"Training cache directory is incomplete: {cache_path.parent}")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if training_settings["mode"] == "epochs":
        epoch_limit = training_settings["epochs"]
        should_continue = lambda epoch, loss: epoch < epoch_limit
    else:
        target_loss = training_settings["target_loss"]
        should_continue = lambda epoch, loss: loss > target_loss

    train_model(model, data, device, should_continue)
    checkpoint = {
        "metadata": metadata,
        "state_dict": {
            name: tensor.detach().cpu()
            for name, tensor in model.state_dict().items()
        },
    }
    temporary_path = cache_path.with_suffix(".tmp")
    torch.save(checkpoint, temporary_path)
    temporary_path.replace(cache_path)
    print(f"学習済みモデルをキャッシュしました: {cache_path}")
    return model


@torch.no_grad()
def complete(model, tokenizer, prompt, device, max_new_tokens=160, max_len=128):
    token_ids = tokenizer.encode(prompt)
    if not token_ids:
        raise ValueError("Prompt must contain at least one character")

    model.eval()
    generated_ids = []
    for _ in range(max_new_tokens):
        context = torch.tensor(
            [token_ids[-max_len:]],
            dtype=torch.long,
            device=device,
        )
        logits = model(context)[:, -1, :].squeeze(0)
        logits = logits / 0.8
        top_values, _ = torch.topk(logits, min(8, logits.numel()))
        logits[logits < top_values[-1]] = float("-inf")
        probabilities = F.softmax(logits, dim=-1)
        next_token = torch.multinomial(probabilities, num_samples=1).item()
        token_ids.append(next_token)
        generated_ids.append(next_token)
        if tokenizer.decode([next_token]) == "\n":
            break
    return tokenizer.decode(generated_ids).strip()


def _read_positive_int(prompt, default):
    while True:
        value = input(f"{prompt} [{default}]: ").strip()
        if not value:
            return default
        try:
            parsed = int(value)
            if parsed < 1:
                raise ValueError
            return parsed
        except ValueError:
            print("1以上の整数を入力してください。")


def benchmark():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== 日本語会話データセットで学習: {device} ===")
    print(
        f"データセット: {CONVERSATION_DATASET} "
        "(ライセンス表記を確認し、商用利用は避けてください)"
    )
    max_conversations = _read_positive_int("学習する会話数", 500)
    conversations = load_japanese_conversations(
        max_conversations=max_conversations
    )
    conversation_text = "\n".join(conversations)
    tokenizer = CharTokenizer(conversation_text)
    data = torch.tensor(tokenizer.encode(conversation_text), dtype=torch.long)
    print(
        f"学習データ: {len(conversations)} 会話 / {data.numel():,} 文字 / "
        f"語彙数 {tokenizer.vocab_size:,}"
    )

    while True:
        mode = input("学習方法を選択してください [1: epoch数 / 2: loss閾値]: ").strip()
        try:
            if mode == "1":
                epochs = int(input("学習epoch数: "))
                if epochs < 1:
                    raise ValueError("epoch数は1以上を指定してください。")
                training_settings = {"mode": "epochs", "epochs": epochs}
                break
            if mode == "2":
                target_loss = float(input("目標loss (> 0): "))
                if not (0 < target_loss < float("inf")):
                    raise ValueError("目標lossは0より大きい値を指定してください。")
                training_settings = {"mode": "loss", "target_loss": target_loss}
                break
            print("1または2を入力してください。")
        except ValueError as error:
            print(f"入力エラー: {error}")

    model = load_or_train_model(
        tokenizer,
        data,
        device,
        training_settings,
    )
    print(
        "日本語の複数ターン会話データで学習しました。"
        "データセットはWikipedia記事を元に生成された知識QA形式です。"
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
            print("空の入力です。")
            continue

        conversation += f"ユーザー: {user_text}\nアシスタント:"
        answer = complete(model, tokenizer, conversation, device)
        if not answer:
            answer = "（応答を生成できませんでした）"
        print(f"アシスタント: {answer}")
        conversation += f"{answer}\n"


if __name__ == "__main__":
    benchmark()
