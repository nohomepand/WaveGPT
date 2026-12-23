import hashlib
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

class EnvFS():
    def __init__(self, root_path: str | Path="/"):
        self.root_path = Path(root_path).resolve()

    def dirpath(self, *parts: str) -> Path:
        tmp = self.root_path.joinpath(*parts)
        tmp.mkdir(parents=True, exist_ok=True)
        return tmp

    def path(self, *parts: str) -> Path:
        return self.root_path.joinpath(*parts)


class LocalFS(EnvFS):
    def __init__(self, root_path=None):
        if root_path is None:
            root_path = Path(__file__).resolve().parents[2] / "data"
        super().__init__(root_path)

class GoogleDriveFS(EnvFS):
    def __init__(self, root_path=None):
        from google.colab import drive
        if root_path is None:
            root_path = Path("/content/drive/MyDrive/data")
        super().__init__(root_path)
        drive.mount("/content/drive", force_remount=True)

UNKNOWN_TOKEN = "\0"
CONVERSATION_DATASET = "shi3z/Japanese_Wikipedia_Conversation"
CONVERSATION_FORMAT_VERSION = 2
DATASET_CHOICES = {
    "1": ("会話型Wikipedia QA", "shi3z/Japanese_Wikipedia_Conversation"),
    "2": ("日本語Wikipedia本文", "izumi-lab/wikipedia-ja-20230720"),
    "3": ("カスタムHugging Faceデータセット", None),
}

COMPLETION_TEST_TEXTS = [
    "こんにちわ",
    "日本の首都は？",
    "Where is capital of Japan?",
    "日本語で自己紹介してください",
    "Pythonとは?",
    "Wikipediaとは?",
]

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


def _huggingface_cache_dir(fs: EnvFS):
    cache_dir = fs.dirpath("huggingface_cache")
    return str(cache_dir)


def load_japanese_conversations(fs: EnvFS, max_conversations=500):
    if max_conversations < 1:
        raise ValueError("max_conversations must be at least 1")

    cache_root = fs.dirpath("eval5_cache", "conversations")
    dataset_key = CONVERSATION_DATASET.replace("/", "--")
    cache_path = cache_root / f"{dataset_key}-{max_conversations}.json"
    if cache_path.is_file():
        conversations = json.loads(cache_path.read_text(encoding="utf-8"))
        if not isinstance(conversations, list) or not conversations:
            raise RuntimeError(f"Japanese conversation cache is invalid: {cache_path}")
        print(f"日本語会話データのキャッシュを読み込みました: {len(conversations)} 会話")
        return conversations

    from datasets import load_dataset

    print(f"Hugging Faceから日本語会話データを取得中 ({CONVERSATION_DATASET})...")
    dataset = load_dataset(
        CONVERSATION_DATASET,
        split="train",
        streaming=True,
        cache_dir=_huggingface_cache_dir(fs),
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
        raise RuntimeError(f"No usable conversations were downloaded from {CONVERSATION_DATASET}")

    temporary_path = cache_path.with_suffix(".tmp")
    temporary_path.write_text(json.dumps(conversations, ensure_ascii=False), encoding="utf-8")
    temporary_path.replace(cache_path)
    print(f"会話データを保存しました: {cache_path}")
    return conversations


def load_wikipedia_texts(fs: EnvFS, max_documents=1000):
    if max_documents < 1:
        raise ValueError("max_documents must be at least 1")

    cache_root = fs.dirpath("eval5_cache", "wikipedia")
    dataset_key = "izumi-lab--wikipedia-ja-20230720"
    cache_path = cache_root / f"{dataset_key}-{max_documents}.json"
    if cache_path.is_file():
        texts = json.loads(cache_path.read_text(encoding="utf-8"))
        if not isinstance(texts, list) or not texts:
            raise RuntimeError(f"Japanese Wikipedia cache is invalid: {cache_path}")
        print(f"日本語Wikipediaのキャッシュを読み込みました: {len(texts)} 文書")
        return texts

    from datasets import load_dataset

    print("Hugging Faceから日本語Wikipedia本文を取得中...")
    dataset = load_dataset(
        "izumi-lab/wikipedia-ja-20230720",
        split="train",
        streaming=True,
        cache_dir=_huggingface_cache_dir(fs),
    )
    texts = []
    for item in dataset:
        text = item.get("text")
        if not isinstance(text, str):
            continue
        text = text.strip()
        if len(text) < 100:
            continue
        texts.append(text + "\n")
        if len(texts) >= max_documents:
            break

    if not texts:
        raise RuntimeError("No usable Japanese Wikipedia documents were downloaded")

    temporary_path = cache_path.with_suffix(".tmp")
    temporary_path.write_text(json.dumps(texts, ensure_ascii=False), encoding="utf-8")
    temporary_path.replace(cache_path)
    print(f"日本語Wikipediaを保存しました: {cache_path}")
    return texts


def load_custom_huggingface_texts(fs: EnvFS, dataset_name, max_documents=1000):
    if not dataset_name:
        raise ValueError("dataset_name must not be empty")

    from datasets import load_dataset

    print(f"Hugging Faceデータセットを取得中: {dataset_name}")
    dataset = load_dataset(
        dataset_name,
        split="train",
        streaming=True,
        cache_dir=_huggingface_cache_dir(fs),
    )
    texts = []
    for item in dataset:
        text = next(
            (
                item.get(field)
                for field in ("text", "content", "body")
                if isinstance(item.get(field), str)
            ),
            None,
        )
        if text and text.strip():
            texts.append(text.strip() + "\n")
        if len(texts) >= max_documents:
            break
    if not texts:
        raise RuntimeError(
            f"No usable text field (text/content/body) found in {dataset_name}"
        )
    return texts


def dct_1d(x):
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


def resize_last_dim(x, target_size, mode):
    if x.shape[-1] == target_size:
        return x.clone()
    if mode == "stretch":
        if x.shape[-1] == 1:
            return x.repeat(*([1] * (x.ndim - 1)), target_size)
        old_positions = torch.linspace(0.0, 1.0, x.shape[-1], device=x.device)
        new_positions = torch.linspace(0.0, 1.0, target_size, device=x.device)
        result = torch.empty((*x.shape[:-1], target_size), device=x.device, dtype=x.dtype)
        for i, position in enumerate(new_positions):
            position = position.item() * (x.shape[-1] - 1)
            left = int(position)
            right = min(left + 1, x.shape[-1] - 1)
            fraction = position - left
            result[..., i] = x[..., left] * (1 - fraction) + x[..., right] * fraction
        return result
    if mode == "repeat":
        repeats = (target_size + x.shape[-1] - 1) // x.shape[-1]
        return x.repeat(*([1] * (x.ndim - 1)), repeats)[..., :target_size].clone()
    raise ValueError(f"Unknown resize mode: {mode}")


def resize_positional_embedding(x, target_len, target_size, mode):
    if x.shape[0] == target_len:
        resized = x
    elif mode == "stretch":
        resized = F.interpolate(
            x.unsqueeze(0).transpose(1, 2),
            size=target_len,
            mode="linear",
            align_corners=False,
        ).transpose(1, 2).squeeze(0)
    elif mode == "repeat":
        repeats = (target_len + x.shape[0] - 1) // x.shape[0]
        resized = x.repeat(repeats, 1)[:target_len]
    else:
        raise ValueError(f"Unknown resize mode: {mode}")
    return resize_last_dim(resized, target_size, mode)


def resize_linear_weight(weight, out_features, in_features, mode):
    result = resize_last_dim(weight, in_features, mode)
    if result.shape[0] != out_features:
        result = resize_last_dim(result.transpose(0, 1), out_features, mode).transpose(0, 1)
    return result


class FastSpectralBlock(nn.Module):

    def __init__(self, comp_dim, num_blocks=4):
        super().__init__()
        if comp_dim % num_blocks != 0:
            raise ValueError("comp_dim must be divisible by num_blocks")
        self.num_blocks = num_blocks
        self.block_size = comp_dim // num_blocks
        self.gain1 = nn.Parameter(torch.ones(comp_dim))
        self.gain2 = nn.Parameter(torch.ones(comp_dim))
        self.decay = nn.Parameter(torch.randn(comp_dim) * 0.1)
        self.token_scale = nn.Parameter(torch.ones(comp_dim) * 0.5)
        self.block_weights = nn.Parameter(
            torch.randn(num_blocks, num_blocks, self.block_size) * 0.05
        )
        self.bias = nn.Parameter(torch.zeros(num_blocks, self.block_size))
        self.window_proj = nn.Linear(comp_dim, comp_dim)

    def channel_mix(self, x):
        B, S, D = x.shape
        h = x * self.gain2
        h_blocks = h.view(B, S, self.num_blocks, self.block_size)
        out = (
            torch.einsum("bsih,ioh->bsoh", h_blocks, self.block_weights) + self.bias
        ).reshape(B, S, D)
        return x + out * torch.sigmoid(self.window_proj(out))

    def forward(self, x):
        B, S, D = x.shape
        h = x * self.gain1
        pos = torch.arange(S, device=x.device).unsqueeze(1)
        dist = pos - pos.T
        mask = (dist >= 0).float()
        decay_rates = torch.sigmoid(self.decay)
        weights = (
            decay_rates.view(1, 1, D) ** dist.clamp(min=0).unsqueeze(-1)
        ) * mask.unsqueeze(-1)
        mixed = x + torch.einsum("ijd,bjd->bid", weights, h) * self.token_scale
        return self.channel_mix(mixed)

    def forward_recurrent(self, x, state):
        decay_rates = torch.sigmoid(self.decay)
        state = decay_rates * state + x * self.gain1
        mixed = x + state * self.token_scale
        out = mixed.unsqueeze(1)
        h = out * self.gain2
        h_blocks = h.view(out.shape[0], out.shape[1], self.num_blocks, self.block_size)
        channel_out = (
            torch.einsum("bsih,ioh->bsoh", h_blocks, self.block_weights) + self.bias
        ).reshape(out.shape[0], out.shape[1], -1)
        out = mixed + channel_out.squeeze(1) * torch.sigmoid(
            self.window_proj(channel_out.squeeze(1))
        )
        return out, state


class SpectralCompressedLM(nn.Module):

    def __init__(
        self,
        vocab_size,
        embed_dim=128,
        compression_ratio=1.0,
        num_layers=4,
        max_len=128,
    ):
        super().__init__()
        if embed_dim & (embed_dim - 1):
            raise ValueError("embed_dim must be a power of two")
        self.embed_dim = embed_dim
        self.comp_dim = int(embed_dim * compression_ratio)
        if self.comp_dim & (self.comp_dim - 1):
            raise ValueError("comp_dim must be a power of two")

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
        x_freq = self.freq_embed[idx] + self.freq_pos_embed[:S].unsqueeze(0)
        for block in self.blocks:
            x_freq = block(x_freq)
        return self.lm_head(x_freq)

    @torch.no_grad()
    def init_states(self, batch_size, device):
        dtype = self.freq_embed.dtype
        return [torch.zeros(batch_size, self.comp_dim, device=device, dtype=dtype)
                for _ in self.blocks]

    @torch.no_grad()
    def step_recurrent(self, token_ids, position, states):
        pos = position % self.freq_pos_embed.shape[0]
        x = self.freq_embed[token_ids] + self.freq_pos_embed[pos]
        for i, block in enumerate(self.blocks):
            x, states[i] = block.forward_recurrent(x, states[i])
        return self.lm_head(x), states


def expand_spectral_model(
    model,
    vocab_size,
    target_embed_dim,
    resize_mode,
    device,
    target_num_layers=None,
    target_max_len=None,
):
    target_comp_dim = int(target_embed_dim * model.comp_dim / model.embed_dim)
    target_num_layers = target_num_layers or len(model.blocks)
    target_max_len = target_max_len or model.freq_pos_embed.shape[0]
    expanded = SpectralCompressedLM(
        vocab_size,
        embed_dim=target_embed_dim,
        compression_ratio=target_comp_dim / target_embed_dim,
        num_layers=target_num_layers,
        max_len=target_max_len,
    ).to(device)

    with torch.no_grad():
        expanded.freq_embed.copy_(
            resize_last_dim(model.freq_embed, target_comp_dim, resize_mode)
        )
        expanded.freq_pos_embed.copy_(
            resize_positional_embedding(
                model.freq_pos_embed,
                target_max_len,
                target_comp_dim,
                resize_mode,
            )
        )
        expanded.lm_head.weight.copy_(
            resize_linear_weight(model.lm_head.weight, vocab_size, target_comp_dim, resize_mode)
        )
        for old_block, new_block in zip(model.blocks, expanded.blocks[:len(model.blocks)]):
            new_block.gain1.copy_(resize_last_dim(old_block.gain1, target_comp_dim, resize_mode))
            new_block.gain2.copy_(resize_last_dim(old_block.gain2, target_comp_dim, resize_mode))
            new_block.decay.copy_(resize_last_dim(old_block.decay, target_comp_dim, resize_mode))
            new_block.token_scale.copy_(resize_last_dim(old_block.token_scale, target_comp_dim, resize_mode))
            new_block.block_weights.copy_(
                resize_last_dim(old_block.block_weights, new_block.block_size, resize_mode)
            )
            new_block.bias.copy_(resize_last_dim(old_block.bias, new_block.block_size, resize_mode))
            new_block.window_proj.weight.copy_(
                resize_linear_weight(
                    old_block.window_proj.weight,
                    target_comp_dim,
                    target_comp_dim,
                    resize_mode,
                )
            )
            new_block.window_proj.bias.copy_(
                resize_last_dim(old_block.window_proj.bias, target_comp_dim, resize_mode)
            )
    return expanded


def estimate_unigram_ce(data):
    counts = torch.bincount(data, minlength=int(data.max().item()) + 1).float()
    counts = counts[counts > 0]
    probabilities = counts / counts.sum()
    return float(-(probabilities * probabilities.log()).sum().item())


def _run_completion_tests(model, tokenizer, device):
    devices = []
    if device.type == "cuda":
        devices = [
            device.index if device.index is not None else torch.cuda.current_device()
        ]

    with torch.random.fork_rng(devices=devices):
        print("completionテスト:")
        for prompt in COMPLETION_TEST_TEXTS:
            output = complete(model, tokenizer, prompt, device)
            print(f"  {prompt} -> {output}")


def train_model(
    model,
    tokenizer,
    train_data,
    validation_data,
    device,
    target_loss,
    resize_mode,
    max_embed_dim,
    seq_len=64,
    batch_size=64,
    min_epochs_per_stage=5,
    target_loss_patience=3,
    lr_decay_on_expand=0.5,
    max_num_layers=16,
    max_position_len=512,
):
    if train_data.numel() <= seq_len:
        raise ValueError("Training data must contain more tokens than seq_len")
    if validation_data.numel() <= seq_len:
        raise ValueError("Validation data must contain more tokens than seq_len")

    def get_batch():
        starts = torch.randint(train_data.numel() - seq_len, (batch_size,))
        inputs = torch.stack([train_data[i:i + seq_len] for i in starts]).to(device)
        targets = torch.stack([train_data[i + 1:i + seq_len + 1] for i in starts]).to(device)
        return inputs, targets

    @torch.no_grad()
    def validation_loss():
        model.eval()
        available = validation_data.numel() - seq_len
        if available <= 0:
            raise ValueError("Validation data is too short")
        count = min(batch_size, available)
        positions = torch.linspace(
            0, available - 1, count, dtype=torch.long
        )
        inputs = torch.stack(
            [validation_data[i:i + seq_len] for i in positions]
        ).to(device)
        targets = torch.stack(
            [validation_data[i + 1:i + seq_len + 1] for i in positions]
        ).to(device)
        logits = model(inputs)
        return F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            targets.reshape(-1),
        ).item()

    learning_rate = 1e-3
    weight_decay = 0.01
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    steps_per_epoch = max(1, train_data.numel() // (seq_len * batch_size))
    epoch = 0
    stage_epoch = 0
    expansion_streak = 0
    healthy_streak = 0
    previous_validation_loss = None
    validation_worse_streak = 0
    best_validation_loss = float("inf")

    def run_epoch():
        nonlocal model
        nonlocal optimizer, learning_rate, weight_decay
        nonlocal epoch, stage_epoch, expansion_streak, healthy_streak
        nonlocal previous_validation_loss, validation_worse_streak, best_validation_loss

        epoch += 1
        stage_epoch += 1
        model.train()
        total_loss = 0.0
        for _ in range(steps_per_epoch):
            inputs, targets = get_batch()
            loss = F.cross_entropy(
                model(inputs).reshape(-1, model.lm_head.out_features),
                targets.reshape(-1),
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        mean_loss = total_loss / steps_per_epoch
        heldout_loss = validation_loss()
        validation_improved = heldout_loss < best_validation_loss - 1e-3
        validation_worsened = (
            previous_validation_loss is not None
            and heldout_loss > previous_validation_loss + 1e-3
        )
        if validation_improved:
            best_validation_loss = heldout_loss
        if validation_worsened:
            validation_worse_streak += 1
        else:
            validation_worse_streak = 0
        previous_validation_loss = heldout_loss

        print(f"epoch {epoch}: loss={mean_loss:.4f} validation_loss={heldout_loss:.4f} "
              f"embed_dim={model.embed_dim} "
              f"comp_dim={model.comp_dim} block_size={model.blocks[0].block_size}")
        _run_completion_tests(model, tokenizer, device)

        in_healthy_band = mean_loss <= target_loss
        if in_healthy_band and validation_improved:
            healthy_streak += 1
            expansion_streak = 0
        elif in_healthy_band:
            healthy_streak = 0
            expansion_streak = 0
        else:
            healthy_streak = 0
            expansion_streak += 1

        regularized_this_epoch = validation_worse_streak >= 2
        if regularized_this_epoch:
            learning_rate *= 0.5
            weight_decay *= 2.0
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=learning_rate, weight_decay=weight_decay
            )
            validation_worse_streak = 0
            print(
                "held-out lossが悪化したため正則化を強化します "
                f"(lr={learning_rate:.6g}, weight_decay={weight_decay:.6g})"
            )

        if (
            in_healthy_band
            and healthy_streak >= target_loss_patience
            and stage_epoch >= min_epochs_per_stage
        ):
            print(
                f"loss {mean_loss:.4f} が許容帯 "
                f"{target_loss:.4f} に到達し、"
                "held-out lossも連続改善したため、このステージの学習を終了します"
            )
            return True

        if (
            expansion_streak >= target_loss_patience
            and stage_epoch >= min_epochs_per_stage
            and not regularized_this_epoch
        ):
            if model.embed_dim * 2 > max_embed_dim:
                print(f"最大embed_dim {max_embed_dim} に到達したため、拡張を終了します。")
                return True
            target_num_layers = min(max_num_layers, len(model.blocks) * 2)
            target_max_len = min(max_position_len, model.freq_pos_embed.shape[0] * 2)
            print(
                f"loss {mean_loss:.4f} が許容帯 "
                f"{target_loss:.4f} 外に {target_loss_patience} epoch連続し、"
                "ステージ内の最低学習数も満たしたため、ブロックを "
                f"{model.embed_dim}->{model.embed_dim * 2} に拡張し、"
                f"layers={len(model.blocks)}->{target_num_layers}、"
                f"max_len={model.freq_pos_embed.shape[0]}->{target_max_len} に "
                f"{resize_mode} で調整します"
            )
            model = expand_spectral_model(
                model,
                model.lm_head.out_features,
                model.embed_dim * 2,
                resize_mode,
                device,
                target_num_layers=target_num_layers,
                target_max_len=target_max_len,
            )
            learning_rate *= lr_decay_on_expand
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=learning_rate, weight_decay=weight_decay
            )
            stage_epoch = 0
            expansion_streak = 0
            healthy_streak = 0

        return False

    while True:
        try:
            should_stop = run_epoch()
        except KeyboardInterrupt:
            print(f"\n学習を中断しました。epoch {epoch} の処理中のモデルを返します。")
            return model, epoch
        if should_stop:
            return model, epoch


def load_or_train_model(
    fs: EnvFS,
    tokenizer,
    data,
    device,
    target_loss,
    resize_mode,
    max_embed_dim,
    initial_embed_dim=16,
    compression_ratio=1.0,
    num_layers=4,
    max_len=128,
    min_epochs_per_stage=5,
    target_loss_patience=3,
    dataset_name=CONVERSATION_DATASET,
):
    validation_fraction = 0.1
    seq_len = 64
    split_index = int(data.numel() * (1.0 - validation_fraction))
    split_index = max(seq_len + 1, min(split_index, data.numel() - seq_len - 1))
    train_data = data[:split_index]
    validation_data = data[split_index:]
    static_metadata = {
        "dataset_sha256": hashlib.sha256(data.numpy().tobytes()).hexdigest(),
        "model_version": 8,
        "dataset_name": dataset_name,
        "conversation_format_version": CONVERSATION_FORMAT_VERSION,
        "vocab_size": tokenizer.vocab_size,
        "initial_embed_dim": initial_embed_dim,
        "compression_ratio": compression_ratio,
        "num_layers": num_layers,
        "max_len": max_len,
        "target_loss": target_loss,
        "validation_fraction": validation_fraction,
        "seq_len": seq_len,
        "train_token_count": int(train_data.numel()),
        "validation_token_count": int(validation_data.numel()),
        "resize_mode": resize_mode,
        "max_embed_dim": max_embed_dim,
        "min_epochs_per_stage": min_epochs_per_stage,
        "target_loss_patience": target_loss_patience,
    }
    cache_key = hashlib.sha256(
        json.dumps(static_metadata, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:20]
    cache_path = fs.dirpath("eval5_cache", cache_key) / "model.pt"

    model = SpectralCompressedLM(
        tokenizer.vocab_size, initial_embed_dim, compression_ratio, num_layers, max_len
    ).to(device)
    if cache_path.is_file():
        checkpoint = torch.load(cache_path, map_location=device, weights_only=True)
        for key, value in static_metadata.items():
            if key in {"final_embed_dim", "final_num_layers", "final_max_len"}:
                continue
            if checkpoint.get("metadata", {}).get(key) != value:
                raise RuntimeError(f"Training cache metadata mismatch: {cache_path}")
        model = SpectralCompressedLM(
            tokenizer.vocab_size,
            embed_dim=checkpoint["metadata"]["final_embed_dim"],
            compression_ratio=compression_ratio,
            num_layers=checkpoint["metadata"].get("final_num_layers", num_layers),
            max_len=checkpoint["metadata"].get("final_max_len", max_len),
        ).to(device)
        model.load_state_dict(checkpoint["state_dict"])
        print(f"同一の学習条件のキャッシュを読み込みました: {cache_path}")
        return model

    model, epoch = train_model(
        model,
        tokenizer,
        train_data,
        validation_data,
        device,
        target_loss,
        resize_mode,
        max_embed_dim,
        seq_len=seq_len,
        min_epochs_per_stage=min_epochs_per_stage,
        target_loss_patience=target_loss_patience,
    )
    metadata = dict(static_metadata)
    metadata["final_embed_dim"] = model.embed_dim
    metadata["final_num_layers"] = len(model.blocks)
    metadata["final_max_len"] = model.freq_pos_embed.shape[0]
    metadata["epochs"] = epoch
    checkpoint = {
        "metadata": metadata,
        "state_dict": {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()},
    }
    temporary_path = cache_path.with_suffix(".tmp")
    torch.save(checkpoint, temporary_path)
    temporary_path.replace(cache_path)
    print(f"学習済みモデルをキャッシュしました: {cache_path}")
    return model


@torch.no_grad()
def complete(model, tokenizer, prompt, device, max_new_tokens=160):
    token_ids = tokenizer.encode(prompt)
    if not token_ids:
        raise ValueError("Prompt must contain at least one character")

    model.eval()
    states = model.init_states(1, device)
    prompt_ids = torch.tensor([token_ids[-model.freq_pos_embed.shape[0]:]],
                              dtype=torch.long, device=device)
    logits = None
    for position in range(prompt_ids.shape[1]):
        logits, states = model.step_recurrent(prompt_ids[:, position], position, states)

    generated_ids = []
    position = prompt_ids.shape[1]
    for _ in range(max_new_tokens):
        logits = logits / 0.8
        top_values, _ = torch.topk(logits.squeeze(0), min(8, logits.shape[-1]))
        logits = logits.clone()
        logits[logits < top_values[-1]] = float("-inf")
        probabilities = F.softmax(logits.squeeze(0), dim=-1)
        next_token = torch.multinomial(probabilities, num_samples=1)
        next_id = next_token.item()
        generated_ids.append(next_id)
        if tokenizer.decode([next_id]) == "\n":
            break
        logits, states = model.step_recurrent(next_token, position, states)
        position += 1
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


def benchmark(fs: EnvFS):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== eval5 日本語データで自動拡張学習: {device} ===")
    print("データセットを選択してください:")
    for key, (label, dataset_name) in DATASET_CHOICES.items():
        suffix = dataset_name or "データセット名を入力"
        print(f"{key}: {label} ({suffix})")
    dataset_choice = input("選択 [1]: ").strip() or "1"
    if dataset_choice not in DATASET_CHOICES:
        raise ValueError("1, 2, または 3を選択してください")

    if dataset_choice == "1":
        max_conversations = _read_positive_int("学習する会話数", 500)
        source_texts = load_japanese_conversations(fs, max_conversations)
        source_label = f"conversation:{CONVERSATION_DATASET}:{max_conversations}"
    elif dataset_choice == "2":
        max_documents = _read_positive_int("学習するWikipedia文書数", 1000)
        source_texts = load_wikipedia_texts(fs, max_documents)
        source_label = f"wikipedia:izumi-lab/wikipedia-ja-20230720:{max_documents}"
    else:
        dataset_name = input("Hugging Faceデータセット名: ").strip()
        max_documents = _read_positive_int("学習する文書数", 1000)
        source_texts = load_custom_huggingface_texts(fs, dataset_name, max_documents)
        source_label = f"custom:{dataset_name}:{max_documents}"

    conversation_text = "\n".join(source_texts)
    tokenizer = CharTokenizer(conversation_text)
    data = torch.tensor(tokenizer.encode(conversation_text), dtype=torch.long)
    print(f"学習データ: {len(source_texts)} 件 / {data.numel():,} 文字 / 語彙数 {tokenizer.vocab_size:,}")
    print(f"データソース: {source_label}")

    while True:
        try:
            target_loss = float(input("ブロック拡張のloss閾値 L (> 0): "))
            if not (0 < target_loss < float("inf")):
                raise ValueError
            break
        except ValueError:
            print("正の有限値を入力してください。")

    print("容量移植方式 [1: 引き延ばす / 2: 繰り返す]")
    resize_mode = "stretch" if input("選択 [1]: ").strip() != "2" else "repeat"
    max_embed_dim = _read_positive_int("最大embed_dim（2の累乗）", 1024)
    if max_embed_dim & (max_embed_dim - 1):
        raise ValueError("最大embed_dimは2の累乗で指定してください")
    min_epochs_per_stage = _read_positive_int("各サイズでの最低学習epoch数", 5)
    target_loss_patience = _read_positive_int("拡張判定に必要なloss閾値連続回数", 3)
    while True:
        try:
            compression_ratio = float(input("圧縮比率（0.1～1.0） [1.0]: ").strip() or "1.0")
            if not (0.1 <= compression_ratio <= 1.0):
                raise ValueError
            break
        except ValueError:
            print("圧縮比率は0.1～1.0の範囲で指定してください")

    upper_loss = estimate_unigram_ce(data)
    if upper_loss <= target_loss:
        upper_loss = target_loss + 1.0
    target_loss = min(target_loss, upper_loss)
    print(
        f"自動推定した学習上限loss（unigram CE）: {upper_loss:.4f}; "
        f"許容帯: {target_loss:.4f}"
    )
    model = load_or_train_model(
        fs,
        tokenizer,
        data,
        device,
        target_loss,
        resize_mode,
        max_embed_dim,
        min_epochs_per_stage=min_epochs_per_stage,
        target_loss_patience=target_loss_patience,
        dataset_name=source_label,
        compression_ratio=compression_ratio,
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
