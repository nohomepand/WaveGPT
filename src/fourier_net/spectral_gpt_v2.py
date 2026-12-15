import hashlib
import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, T5Tokenizer


# ==========================================
# 1. DCT変換ユーティリティ
# ==========================================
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


# ==========================================
# 2. 周波数適応型ミックス精度量子化 Embedding
#    低周波(重要) -> FP16 / 高周波(微細) -> INT8
# ==========================================
class FrequencyAdaptiveEmbedding(nn.Module):
    def __init__(self, dct_wte, low_freq_ratio=0.25):
        super().__init__()
        vocab_size, comp_dim = dct_wte.shape
        self.low_dim = max(1, int(comp_dim * low_freq_ratio))
        self.high_dim = comp_dim - self.low_dim

        self.weight = nn.Parameter(dct_wte)
        self.is_quantized = False

        self.register_buffer("low_fp16", torch.zeros((vocab_size, self.low_dim), dtype=torch.float16))
        self.register_buffer("high_int8", torch.zeros((vocab_size, self.high_dim), dtype=torch.int8))
        self.register_buffer("high_scale", torch.ones((vocab_size, 1), dtype=torch.float16))

    def quantize(self):
        with torch.no_grad():
            w = self.weight.data.float()
            self.low_fp16.copy_(w[:, :self.low_dim].to(torch.float16))

            if self.high_dim > 0:
                w_high = w[:, self.low_dim:]
                max_val = w_high.abs().max(dim=1, keepdim=True)[0].clamp(min=1e-5)
                scale = max_val / 127.0
                self.high_int8.copy_(torch.round(w_high / scale).clamp(-127, 127).to(torch.int8))
                self.high_scale.copy_(scale.to(torch.float16))

            self.is_quantized = True
            del self.weight

    def forward(self, idx):
        if not self.is_quantized:
            return self.weight[idx]
        low = self.low_fp16[idx]
        if self.high_dim > 0:
            high = self.high_int8[idx].to(low.dtype) * self.high_scale[idx]
            return torch.cat([low, high], dim=-1)
        return low


# ==========================================
# 3. 出力層のボトルネック解消 (SVD低ランク分解 + INT8量子化)
# ==========================================
class QuantizedLowRankSpectralHead(nn.Module):
    def __init__(self, comp_dim, vocab_size, rank=64, init_dct_embed=None):
        super().__init__()
        self.proj_down = nn.Linear(comp_dim, rank, bias=False)
        self.proj_up = nn.Linear(rank, vocab_size, bias=False)

        if init_dct_embed is not None:
            with torch.no_grad():
                U, S, Vh = torch.linalg.svd(init_dct_embed.float(), full_matrices=False)
                self.proj_down.weight.copy_(
                    (Vh[:rank, :] * torch.sqrt(S[:rank]).unsqueeze(1)).to(init_dct_embed.dtype)
                )
                self.proj_up.weight.copy_(
                    (U[:, :rank] * torch.sqrt(S[:rank]).unsqueeze(0)).to(init_dct_embed.dtype)
                )

        self.is_quantized = False
        self.register_buffer("weight_int8", torch.zeros((vocab_size, rank), dtype=torch.int8))
        self.register_buffer("weight_scale", torch.ones((vocab_size, 1), dtype=torch.float16))

    def quantize(self):
        with torch.no_grad():
            w = self.proj_up.weight.data.float()
            max_val = w.abs().max(dim=1, keepdim=True)[0].clamp(min=1e-5)
            scale = max_val / 127.0
            self.weight_int8.copy_(torch.round(w / scale).clamp(-127, 127).to(torch.int8))
            self.weight_scale.copy_(scale.to(self.proj_down.weight.dtype))
            self.is_quantized = True
            del self.proj_up

    def forward(self, x):
        h = self.proj_down(x)
        if self.is_quantized:
            w_dequant = self.weight_int8.to(h.dtype) * self.weight_scale
            return F.linear(h, w_dequant)
        return self.proj_up(h)


# ==========================================
# 4. 超長期記憶マルチスケール減衰ブロック
# ==========================================
class MultiScaleSpectralBlock(nn.Module):
    def __init__(self, comp_dim, num_heads=8, num_blocks=4):
        super().__init__()
        assert comp_dim % num_heads == 0 and comp_dim % num_blocks == 0
        self.comp_dim = comp_dim
        self.num_heads = num_heads
        self.head_dim = comp_dim // num_heads
        self.num_blocks = num_blocks
        self.block_size = comp_dim // num_blocks

        self.gain1 = nn.Parameter(torch.ones(comp_dim))
        self.gain2 = nn.Parameter(torch.ones(comp_dim))

        decay_rates = torch.linspace(0.05, 0.9, num_heads)
        decay_logits = torch.logit(decay_rates)
        self.decay_logits = nn.Parameter(
            decay_logits.unsqueeze(1).expand(num_heads, self.head_dim).reshape(-1)
        )
        self.token_scale = nn.Parameter(torch.ones(comp_dim) * 0.25)

        self.block_weights = nn.Parameter(torch.randn(num_blocks, num_blocks, self.block_size) * 0.05)
        self.bias = nn.Parameter(torch.zeros(num_blocks, self.block_size))
        self.window_proj = nn.Linear(comp_dim, comp_dim)

    def _channel_mix(self, x):
        orig_shape = x.shape
        h = x * self.gain2
        h_blocks = h.view(-1, self.num_blocks, self.block_size)
        out = (torch.einsum("bih,ioh->boh", h_blocks, self.block_weights) + self.bias).reshape(orig_shape)
        window = torch.sigmoid(self.window_proj(out))
        return x + out * window

    def forward_parallel(self, x):
        B, S, D = x.shape
        h = x * self.gain1
        pos = torch.arange(S, device=x.device).unsqueeze(1)
        dist = pos - pos.T
        mask = (dist >= 0).to(x.dtype)
        decay_rates = torch.sigmoid(self.decay_logits)
        weights = (decay_rates.view(1, 1, D) ** dist.clamp(min=0).unsqueeze(-1)) * mask.unsqueeze(-1)
        x = x + torch.einsum("ijd,bjd->bid", weights, h) * self.token_scale
        return self._channel_mix(x)

    def forward_recurrent(self, x_t, state):
        h_t = x_t * self.gain1
        decay_rates = torch.sigmoid(self.decay_logits)
        new_state = decay_rates * state + h_t
        x_t = x_t + new_state * self.token_scale
        out_t = self._channel_mix(x_t)
        return out_t, new_state


# ==========================================
# 5. 超軽量・高度なサンプリング対応 周波数GPTモデル
# ==========================================
class UltraCompactSpectralGPT(nn.Module):
    def __init__(
        self,
        vocab_size,
        embed_dim,
        compression_ratio=0.5,
        rank=64,
        num_layers=4,
        init_embedding=None,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.compression_ratio = compression_ratio
        self.rank = rank
        self.num_layers = num_layers
        self.is_trained = 0
        self.distillation_metadata = None
        self.comp_dim = int(embed_dim * compression_ratio)
        if init_embedding is None:
            dct_wte = torch.randn(vocab_size, self.comp_dim) / math.sqrt(self.comp_dim)
        else:
            if init_embedding.shape != (vocab_size, embed_dim):
                raise ValueError(
                    "Initial embedding shape does not match the model: "
                    f"{tuple(init_embedding.shape)} != {(vocab_size, embed_dim)}"
                )
            dct_wte = dct_1d(init_embedding.detach().float())[:, :self.comp_dim]

        self.freq_embed = FrequencyAdaptiveEmbedding(dct_wte, low_freq_ratio=0.25)
        self.blocks = nn.ModuleList([
            MultiScaleSpectralBlock(self.comp_dim, num_heads=8, num_blocks=4)
            for _ in range(num_layers)
        ])
        self.lm_head = QuantizedLowRankSpectralHead(
            self.comp_dim, vocab_size, rank=rank, init_dct_embed=dct_wte
        )

    def save_pretrained(self, save_directory):
        save_directory = Path(save_directory)
        save_directory.mkdir(parents=True, exist_ok=True)
        config = {
            "vocab_size": self.vocab_size,
            "embed_dim": self.embed_dim,
            "compression_ratio": self.compression_ratio,
            "rank": self.rank,
            "num_layers": self.num_layers,
            "quantized": self.freq_embed.is_quantized and self.lm_head.is_quantized,
            "dtype": str(next(self.parameters()).dtype).removeprefix("torch."),
            "is_trained": self.is_trained,
        }
        if self.distillation_metadata is not None:
            config["distillation"] = self.distillation_metadata
        (save_directory / "config.json").write_text(
            json.dumps(config, indent=2) + "\n", encoding="utf-8"
        )
        torch.save(self.state_dict(), save_directory / "pytorch_model.bin")

    @classmethod
    def from_pretrained(cls, load_directory, map_location: str | torch.device = "cpu"):
        load_directory = Path(load_directory)
        config = json.loads((load_directory / "config.json").read_text(encoding="utf-8"))
        model = cls(
            vocab_size=config["vocab_size"],
            embed_dim=config["embed_dim"],
            compression_ratio=config["compression_ratio"],
            rank=config["rank"],
            num_layers=config["num_layers"],
        )
        dtype = getattr(torch, config.get("dtype", "float32"))
        model.to(dtype=dtype)
        if config.get("quantized", False):
            model.apply_mixed_quantization()
        state_dict = torch.load(
            load_directory / "pytorch_model.bin",
            map_location=map_location,
            weights_only=True,
        )
        model.load_state_dict(state_dict)
        model.is_trained = config.get("is_trained", 0)
        model.distillation_metadata = config.get("distillation")
        return model.to(map_location)

    def apply_mixed_quantization(self):
        self.freq_embed.quantize()
        self.lm_head.quantize()

    def forward(self, idx):
        x = self.freq_embed(idx)
        for block in self.blocks:
            x = block.forward_parallel(x)
        return self.lm_head(x)

    @staticmethod
    def _sample_next_token(logits, generated_ids, temperature=0.8, top_k=40, top_p=0.9, repetition_penalty=1.15):
        if repetition_penalty != 1.0 and generated_ids.numel() > 0:
            for b in range(logits.shape[0]):
                unique_tokens = torch.unique(generated_ids[b])
                score = logits[b, unique_tokens]
                logits[b, unique_tokens] = torch.where(
                    score < 0, score * repetition_penalty, score / repetition_penalty
                )

        if temperature <= 0.0:
            return torch.argmax(logits, dim=-1, keepdim=True)

        logits = logits / temperature

        if top_k > 0:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = float("-inf")

        if 0.0 < top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(logits, descending=True)
            cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
            sorted_indices_to_remove = cumulative_probs > top_p
            sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
            sorted_indices_to_remove[..., 0] = False
            for b in range(logits.shape[0]):
                indices_to_remove = sorted_indices[b, sorted_indices_to_remove[b]]
                logits[b, indices_to_remove] = float("-inf")

        probs = F.softmax(logits, dim=-1)
        return torch.multinomial(probs, num_samples=1)

    @torch.no_grad()
    def stream_generate_o1(
        self,
        prompt_ids,
        max_new_tokens=50,
        temperature=0.8,
        top_k=40,
        top_p=0.9,
        repetition_penalty=1.15,
        suppress_token_ids=None,
    ):
        if prompt_ids.shape[1] == 0:
            raise ValueError("prompt_ids must contain at least one token")
        B = prompt_ids.shape[0]
        device = prompt_ids.device
        dtype = torch.float16 if self.freq_embed.is_quantized else self.freq_embed.weight.dtype

        states = [torch.zeros(B, self.comp_dim, device=device, dtype=dtype) for _ in range(len(self.blocks))]
        for t in range(prompt_ids.shape[1]):
            x_t = self.freq_embed(prompt_ids[:, t])
            for i, block in enumerate(self.blocks):
                x_t, states[i] = block.forward_recurrent(x_t, states[i])

        for _ in range(max_new_tokens):
            logits = self.lm_head(x_t).float()
            if suppress_token_ids:
                token_ids = torch.as_tensor(
                    suppress_token_ids,
                    device=logits.device,
                    dtype=torch.long,
                )
                token_ids = token_ids[
                    (token_ids >= 0) & (token_ids < logits.shape[-1])
                ]
                logits.index_fill_(-1, token_ids, float("-inf"))
            next_token = self._sample_next_token(
                logits, prompt_ids, temperature, top_k, top_p, repetition_penalty
            )
            prompt_ids = torch.cat([prompt_ids, next_token], dim=1)
            yield next_token

            x_t = self.freq_embed(next_token.squeeze(-1))
            for i, block in enumerate(self.blocks):
                x_t, states[i] = block.forward_recurrent(x_t, states[i])

    @torch.no_grad()
    def generate_o1(
        self,
        prompt_ids,
        max_new_tokens=50,
        temperature=0.8,
        top_k=40,
        top_p=0.9,
        repetition_penalty=1.15,
    ):
        generated = prompt_ids.clone()
        for next_token in self.stream_generate_o1(
            prompt_ids,
            max_new_tokens,
            temperature,
            top_k,
            top_p,
            repetition_penalty,
        ):
            generated = torch.cat([generated, next_token], dim=1)
        return generated


# ==========================================
# 6. コーパス読み込み・本格蒸留・Perplexity評価
# ==========================================
def load_training_texts(max_samples=200):
    try:
        from datasets import load_dataset
        print("HuggingFaceから日本語コーパス (izumi-lab/wikipedia-ja-20230720) をストリーミング取得中...")
        ds = load_dataset("izumi-lab/wikipedia-ja-20230720", split="train", streaming=True)
        texts = []
        for item in ds:
            text = item.get("text", "").strip()
            if len(text) > 100:
                texts.append(text[:600])
            if len(texts) >= max_samples:
                break
        if texts:
            print(f"コーパス取得完了: {len(texts)} 件のドキュメント")
            return texts
    except Exception as e:
        print(f"外部コーパス取得をスキップ ({e}) -> 内蔵の拡張日本語データを使用します。")

    base_texts = [
        "人工知能の計算効率を飛躍的に高めるため、離散コサイン変換（DCT）を用いた周波数領域でのニューラルネットワーク演算が研究されています。従来のTransformerは系列長の二乗に比例する計算コストが必要でしたが、状態空間モデルと組み合わせることで定数時間での推論が可能になります。",
        "日本語の自然言語処理モデルでは、語彙数が数万語に及ぶため出力層の重み行列が最大のメモリボトルネックとなります。特異値分解による低ランク近似とINT8量子化を適用することで、表現力を維持したままモデルサイズを10分の1以下に圧縮できます。",
        "人間の記憶と同様に、言語モデルにも直前の文法構造を捉える短期記憶と、文章全体のテーマや冒頭の固有名詞を保持する長期記憶の両方が必要です。マルチスケール減衰を導入することで、数千トークン先の文脈も安定して保持できます。",
        "東京の渋谷駅周辺は再開発が進み、多くのIT企業やスタートアップが集積するテクノロジーの拠点となっています。エンジニアたちは日々新しいアルゴリズムの実装やGPUを用いた高速化技術の開発に取り組んでいます。"
    ]
    return base_texts * max(1, (max_samples // len(base_texts)))


def load_validation_texts(max_samples=100, skip_samples=120):
    if max_samples < 1:
        raise ValueError("max_samples must be at least 1")
    if skip_samples < 0:
        raise ValueError("skip_samples cannot be negative")

    try:
        from datasets import load_dataset

        print(
            "検証用Wikipedia文書をストリーミング取得中 "
            f"(学習用先頭{skip_samples}件を除外)..."
        )
        dataset = load_dataset(
            "izumi-lab/wikipedia-ja-20230720",
            split="train",
            streaming=True,
        )
        texts = []
        skipped = 0
        for item in dataset:
            text = item.get("text", "").strip()
            if len(text) <= 100:
                continue
            if skipped < skip_samples:
                skipped += 1
                continue
            texts.append(text[:600])
            if len(texts) >= max_samples:
                break
        if texts:
            print(f"検証データ取得完了: {len(texts)} 件")
            return texts
    except Exception as error:
        print(f"外部検証データの取得をスキップ ({error})")

    validation_texts = [
        "日本の気象庁は、台風や大雨などの災害が予想される場合に、警報や注意報を発表します。地域の自治体が公開する避難情報を確認し、早めに安全な場所へ移動することが重要です。",
        "植物は光合成によって太陽光のエネルギーを利用し、水と二酸化炭素から糖を作ります。この過程で生じる酸素は、大気中に放出されます。",
        "新幹線の運行計画では、乗客の安全と定時性を保つため、車両の点検や線路の保守が欠かせません。強風や大雪が予想される場合には、速度制限や運休が行われることがあります。",
        "図書館は書籍や資料を収集して保存するだけでなく、地域の人々が学習や調査を行うための場所でもあります。近年は電子書籍やオンラインデータベースの利用も広がっています。",
        "家庭で使う電力を節約するには、照明を必要な場所だけで使い、使っていない電化製品の電源を切る方法があります。断熱性能を高めることも、冷暖房の消費電力を抑える助けになります。",
        "江戸時代には、街道や宿場町が人や物の移動を支えていました。各地の特産品が運ばれ、商業や文化の交流を通じて地域ごとの特色が育まれました。",
        "海洋の調査では、船舶やブイ、人工衛星などを使って水温や潮流を観測します。長期的なデータを比較することで、海の環境変化を把握しやすくなります。",
        "博物館の展示は、実物資料や解説パネル、映像などを組み合わせて構成されます。来館者が背景を理解できるよう、資料の保存と分かりやすい説明の両方が工夫されています。",
    ]
    return validation_texts[:max_samples]


@torch.no_grad()
def evaluate_perplexity(model, tokenizer, eval_texts, device):
    model.eval()
    total_nll = 0.0
    total_tokens = 0
    for text in eval_texts:
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128).input_ids.to(device)
        if inputs.shape[1] < 2:
            continue
        logits = model(inputs).float()
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = inputs[:, 1:].contiguous()
        loss = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1), reduction="sum")
        total_nll += loss.item()
        total_tokens += shift_labels.numel()
    return _perplexity_from_mean_nll(total_nll / max(1, total_tokens))


def train_student(
    teacher,
    student,
    tokenizer=None,
    train_texts=None,
    epochs=8,
    learning_rate=1e-4,
    temperature=2.0,
    kd_weight=0.9,
    weight_decay=0.01,
    max_grad_norm=1.0,
    train_samples=1000,
    max_length=128,
    save_directory=None,
):
    """Distill once per unique model, data, tokenizer, and training configuration."""
    if epochs < 1:
        raise ValueError("epochs must be at least 1")
    if learning_rate <= 0:
        raise ValueError("learning_rate must be greater than 0")
    if temperature <= 0:
        raise ValueError("temperature must be greater than 0")
    if not 0.0 <= kd_weight <= 1.0:
        raise ValueError("kd_weight must be between 0 and 1")
    if weight_decay < 0:
        raise ValueError("weight_decay cannot be negative")
    if max_grad_norm <= 0:
        raise ValueError("max_grad_norm must be greater than 0")
    if train_samples < 1:
        raise ValueError("train_samples must be at least 1")
    if max_length < 2:
        raise ValueError("max_length must be at least 2")
    if tokenizer is None:
        tokenizer = T5Tokenizer.from_pretrained("rinna/japanese-gpt2-small")
    if train_texts is None:
        train_texts = load_training_texts(max_samples=train_samples)
    train_texts = list(train_texts)
    if not train_texts:
        raise ValueError("train_texts must contain at least one text")
    if student.freq_embed.is_quantized or student.lm_head.is_quantized:
        raise ValueError("Train the student before applying mixed quantization")

    teacher_config = getattr(teacher, "config", None)
    metadata = {
        "teacher": {
            "name_or_path": getattr(teacher_config, "_name_or_path", None),
            "commit_hash": getattr(teacher_config, "_commit_hash", None),
        },
        "tokenizer": {
            "name_or_path": getattr(tokenizer, "name_or_path", type(tokenizer).__name__),
            "vocab_size": len(tokenizer),
        },
        "student": {
            "architecture_version": 2,
            "vocab_size": student.vocab_size,
            "embed_dim": student.embed_dim,
            "compression_ratio": student.compression_ratio,
            "rank": student.rank,
            "num_layers": student.num_layers,
        },
        "training": {
            "epochs": epochs,
            "learning_rate": float(learning_rate),
            "temperature": float(temperature),
            "kd_weight": float(kd_weight),
            "weight_decay": float(weight_decay),
            "max_grad_norm": float(max_grad_norm),
            "max_length": max_length,
            "batch_size": 1,
            "optimizer": "AdamW",
        },
        "train_text_count": len(train_texts),
        "train_sample_limit": train_samples,
        "train_texts_sha256": hashlib.sha256(
            json.dumps(
                train_texts,
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest(),
    }
    cache_key = hashlib.sha256(
        json.dumps(
            metadata,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()[:20]
    if save_directory is None:
        cache_root = (
            Path(__file__).resolve().parents[2]
            / "data"
            / (
                f"spectral_gpt_v2_v2_cr{student.compression_ratio:g}_"
                f"rank{student.rank}_layers{student.num_layers}"
            )
            / "distilled"
        )
    else:
        cache_root = Path(save_directory) / "distilled"
    cache_dir = cache_root / cache_key
    config_path = cache_dir / "config.json"

    if cache_dir.exists():
        if not cache_dir.is_dir() or not config_path.is_file():
            raise RuntimeError(f"Distillation cache is incomplete: {cache_dir}")
        cached_config = json.loads(config_path.read_text(encoding="utf-8"))
        if cached_config.get("distillation") != metadata:
            raise RuntimeError(f"Distillation cache metadata mismatch: {cache_dir}")
        state_dict = torch.load(
            cache_dir / "pytorch_model.bin",
            map_location="cpu",
            weights_only=True,
        )
        student.load_state_dict(state_dict)
        student.is_trained = cached_config.get("is_trained", epochs)
        student.distillation_metadata = metadata
        student.eval()
        print(f"同一設定の蒸留キャッシュを再利用しました: {cache_dir}")
        return student

    teacher_device = next(teacher.parameters()).device
    student_device = next(student.parameters()).device
    teacher.eval()
    optimizer = torch.optim.AdamW(
        student.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    for epoch in range(1, epochs + 1):
        student.train()
        total_loss = 0.0
        steps = 0
        for text in train_texts:
            input_ids = tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=max_length,
            ).input_ids
            if input_ids.shape[1] < 2:
                continue

            teacher_input = input_ids.to(teacher_device)
            student_input = input_ids.to(student_device)
            with torch.no_grad():
                teacher_logits = teacher(
                    teacher_input,
                    use_cache=False,
                ).logits[:, :-1, :].float()
            student_logits = student(student_input)[:, :-1, :].float()
            if teacher_logits.shape[-1] != student_logits.shape[-1]:
                raise ValueError(
                    "Teacher/student vocabulary sizes differ: "
                    f"{teacher_logits.shape[-1]} != {student_logits.shape[-1]}"
                )

            labels = student_input[:, 1:]
            teacher_probs = F.softmax(
                teacher_logits.to(student_device) / temperature,
                dim=-1,
            )
            kd_loss = F.kl_div(
                F.log_softmax(
                    student_logits / temperature,
                    dim=-1,
                ).reshape(-1, student_logits.shape[-1]),
                teacher_probs.reshape(-1, teacher_probs.shape[-1]),
                reduction="batchmean",
            ) * (temperature ** 2)
            ce_loss = F.cross_entropy(
                student_logits.reshape(-1, student_logits.shape[-1]),
                labels.reshape(-1),
            )
            loss = kd_weight * kd_loss + (1.0 - kd_weight) * ce_loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), max_grad_norm)
            optimizer.step()
            total_loss += loss.item()
            steps += 1

        if steps == 0:
            raise ValueError("No training text produced at least two tokens")
        print(f"蒸留 epoch {epoch}/{epochs}: loss={total_loss / steps:.4f}")

    student.eval()
    student.is_trained = epochs
    student.distillation_metadata = metadata
    student.save_pretrained(cache_dir)
    print(f"学習済みStudentをキャッシュしました: {cache_dir}")
    return student


@torch.inference_mode()
def evaluate_degradation(teacher, student, input_ids):
    teacher_device = next(teacher.parameters()).device
    student_device = next(student.parameters()).device
    teacher_logits = teacher(
        input_ids.to(teacher_device),
        use_cache=False,
    ).logits.float()
    student_logits = student(input_ids.to(student_device)).float()
    if teacher_logits.shape[-1] != student_logits.shape[-1]:
        raise ValueError(
            "Teacher/student vocabulary sizes differ: "
            f"{teacher_logits.shape[-1]} != {student_logits.shape[-1]}"
        )

    teacher_next_logits = teacher_logits[:, -1, :]
    student_next_logits = student_logits[:, -1, :]
    if input_ids.shape[1] > 1:
        teacher_eval_logits = teacher_logits[:, :-1, :]
        student_eval_logits = student_logits[:, :-1, :]
        labels = input_ids[:, 1:].to(student_device)
        teacher_mean_nll = F.cross_entropy(
            teacher_eval_logits.to(student_device).reshape(
                -1, teacher_eval_logits.shape[-1]
            ),
            labels.reshape(-1),
        ).item()
        student_mean_nll = F.cross_entropy(
            student_eval_logits.reshape(-1, student_eval_logits.shape[-1]),
            labels.reshape(-1),
        ).item()
        teacher_ppl = _perplexity_from_mean_nll(teacher_mean_nll)
        student_ppl = _perplexity_from_mean_nll(student_mean_nll)
        ppl_ratio = _perplexity_from_mean_nll(
            student_mean_nll - teacher_mean_nll
        )
        ppl_increase_pct = (ppl_ratio - 1.0) * 100
    else:
        teacher_mean_nll = None
        student_mean_nll = None
        teacher_ppl = None
        student_ppl = None
        ppl_ratio = None
        ppl_increase_pct = None
        teacher_eval_logits = teacher_next_logits.unsqueeze(1)
        student_eval_logits = student_next_logits.unsqueeze(1)

    teacher_probs = F.softmax(teacher_eval_logits.to(student_device), dim=-1)
    student_log_probs = F.log_softmax(student_eval_logits, dim=-1)
    mean_kl = F.kl_div(
        student_log_probs,
        teacher_probs,
        reduction="sum",
    ).item() / teacher_probs.shape[0] / teacher_probs.shape[1]
    top1_agreement_pct = (
        teacher_eval_logits.to(student_device).argmax(dim=-1)
        == student_eval_logits.argmax(dim=-1)
    ).float().mean().item() * 100
    next_token_teacher_probs = F.softmax(
        teacher_next_logits.to(student_device),
        dim=-1,
    )
    next_token_student_log_probs = F.log_softmax(student_next_logits, dim=-1)
    next_token_kl = F.kl_div(
        next_token_student_log_probs,
        next_token_teacher_probs,
        reduction="sum",
    ).item() / next_token_teacher_probs.shape[0]
    next_token_agreement_pct = (
        teacher_next_logits.to(student_device).argmax(dim=-1)
        == student_next_logits.argmax(dim=-1)
    ).float().mean().item() * 100

    return {
        "teacher_mean_nll": teacher_mean_nll,
        "student_mean_nll": student_mean_nll,
        "teacher_perplexity": teacher_ppl,
        "student_perplexity": student_ppl,
        "perplexity_ratio": ppl_ratio,
        "perplexity_increase_pct": ppl_increase_pct,
        "top1_agreement_pct": top1_agreement_pct,
        "mean_kl_teacher_to_student": mean_kl,
        "next_token_agreement_pct": next_token_agreement_pct,
        "next_token_kl_teacher_to_student": next_token_kl,
        "perplexity_token_count": (
            input_ids.shape[0] * (input_ids.shape[1] - 1)
            if input_ids.shape[1] > 1
            else 0
        ),
        "next_token_count": teacher_next_logits.shape[0],
    }


def _perplexity_from_mean_nll(mean_nll):
    try:
        return math.exp(mean_nll)
    except OverflowError:
        return math.inf


@torch.inference_mode()
def evaluate_degradation_dataset(
    teacher,
    student,
    tokenizer,
    eval_texts,
    max_length=128,
):
    if not eval_texts:
        raise ValueError("eval_texts must contain at least one text")

    teacher.eval()
    student.eval()
    teacher_nll = 0.0
    student_nll = 0.0
    total_tokens = 0
    input_top1_matches = 0.0
    input_kl_sum = 0.0
    next_token_matches = 0.0
    next_token_kl_sum = 0.0
    evaluated_texts = 0

    for index, text in enumerate(eval_texts, start=1):
        input_ids = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
        ).input_ids
        if input_ids.shape[1] < 2:
            continue

        metrics = evaluate_degradation(teacher, student, input_ids)
        token_count = metrics["perplexity_token_count"]
        teacher_nll += metrics["teacher_mean_nll"] * token_count
        student_nll += metrics["student_mean_nll"] * token_count
        total_tokens += token_count
        input_top1_matches += metrics["top1_agreement_pct"] * token_count
        input_kl_sum += metrics["mean_kl_teacher_to_student"] * token_count
        next_token_matches += metrics["next_token_agreement_pct"]
        next_token_kl_sum += metrics["next_token_kl_teacher_to_student"]
        evaluated_texts += 1
        if index % 10 == 0 or index == len(eval_texts):
            print(f"広域検証中: {index}/{len(eval_texts)}文書", end="\r", flush=True)

    if total_tokens == 0:
        raise ValueError("No validation text produced at least two tokens")
    print()

    mean_teacher_nll = teacher_nll / total_tokens
    mean_student_nll = student_nll / total_tokens
    teacher_perplexity = _perplexity_from_mean_nll(mean_teacher_nll)
    student_perplexity = _perplexity_from_mean_nll(mean_student_nll)
    perplexity_ratio = _perplexity_from_mean_nll(
        mean_student_nll - mean_teacher_nll
    )
    return {
        "num_texts": evaluated_texts,
        "num_tokens": total_tokens,
        "teacher_perplexity": teacher_perplexity,
        "student_perplexity": student_perplexity,
        "perplexity_ratio": perplexity_ratio,
        "perplexity_increase_pct": (perplexity_ratio - 1.0) * 100,
        "top1_agreement_pct": input_top1_matches / total_tokens,
        "mean_kl_teacher_to_student": input_kl_sum / total_tokens,
        "next_token_agreement_pct": next_token_matches / evaluated_texts,
        "next_token_kl_teacher_to_student": next_token_kl_sum / evaluated_texts,
    }


# ==========================================
# 7. Needle-in-a-Haystack (長文記憶保持テスト)
# ==========================================
@torch.no_grad()
def needle_in_a_haystack_test(model, tokenizer, device, haystack_tokens=2048):
    print(f"\n=== Needle-in-a-Haystack 長文記憶テスト (コンテキスト長: 約 {haystack_tokens} トークン) ===")
    model.eval()
    dtype = torch.float16 if model.freq_embed.is_quantized else model.freq_embed.weight.dtype

    needle_text = "【重要機密】秘密の合言葉は『ブルースカイ・プロジェクト』です。"
    filler_unit = "本日は晴天なり。一般的なシステムログの記録を継続しています。"
    question_text = "\n質問：冒頭で伝えられた秘密の合言葉は何ですか？\n回答：秘密の合言葉は『"

    needle_ids = tokenizer(needle_text, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
    filler_ids = tokenizer(filler_unit, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
    question_ids = tokenizer(question_text, return_tensors="pt", add_special_tokens=False).input_ids.to(device)

    states = [torch.zeros(1, model.comp_dim, device=device, dtype=dtype) for _ in range(len(model.blocks))]
    for t in range(needle_ids.shape[1]):
        x_t = model.freq_embed(needle_ids[:, t])
        for i, block in enumerate(model.blocks):
            x_t, states[i] = block.forward_recurrent(x_t, states[i])

    repeats = max(1, haystack_tokens // filler_ids.shape[1])
    total_processed = needle_ids.shape[1]
    t0 = time.time()
    for _ in range(repeats):
        for t in range(filler_ids.shape[1]):
            x_t = model.freq_embed(filler_ids[:, t])
            for i, block in enumerate(model.blocks):
                x_t, states[i] = block.forward_recurrent(x_t, states[i])
        total_processed += filler_ids.shape[1]

    for t in range(question_ids.shape[1]):
        x_t = model.freq_embed(question_ids[:, t])
        for i, block in enumerate(model.blocks):
            x_t, states[i] = block.forward_recurrent(x_t, states[i])

    generated = []
    for _ in range(15):
        logits = model.lm_head(x_t).float()
        next_token = torch.argmax(logits, dim=-1, keepdim=True)
        generated.append(next_token)
        x_t = model.freq_embed(next_token.squeeze(-1))
        for i, block in enumerate(model.blocks):
            x_t, states[i] = block.forward_recurrent(x_t, states[i])

    elapsed = time.time() - t0
    ans_ids = torch.cat(generated, dim=1)
    ans_text = tokenizer.decode(ans_ids[0], skip_special_tokens=True)
    print(f"処理トークン数: {total_processed} tokens | 処理時間: {elapsed:.2f}秒 (O(1)固定メモリ)")
    print(f"モデルの回答: 『{ans_text}")


def get_model_weight_size_bytes(model_directory):
    model_directory = Path(model_directory)
    if not model_directory.is_dir():
        raise NotADirectoryError(f"Model directory does not exist: {model_directory}")

    weight_files = sorted(model_directory.glob("*.safetensors"))
    if not weight_files:
        weight_files = sorted(model_directory.glob("pytorch_model*.bin"))
    if not weight_files:
        raise FileNotFoundError(f"No model weight files found in {model_directory}")
    return sum(weight_file.stat().st_size for weight_file in weight_files)


def runit(cache_dir=None, compression_ratio=0.875, rank=256, num_layers=8):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用デバイス: {device}")

    model_name = "rinna/japanese-gpt2-small"
    print(f"比較用Teacherモデル ({model_name}) をロード中...")
    tokenizer = T5Tokenizer.from_pretrained(model_name)
    teacher = AutoModelForCausalLM.from_pretrained(model_name).to(device)
    teacher.eval()

    if cache_dir is None:
        cache_name = (
            f"spectral_gpt_v2_v2_cr{compression_ratio:g}_"
            f"rank{rank}_layers{num_layers}"
        )
        cache_dir = Path(__file__).resolve().parents[2] / "data" / cache_name
    else:
        cache_dir = Path(cache_dir)

    if cache_dir.exists() and not cache_dir.is_dir():
        raise NotADirectoryError(f"Student cache path is not a directory: {cache_dir}")

    config_path = cache_dir / "config.json"
    if config_path.is_file():
        student = UltraCompactSpectralGPT.from_pretrained(cache_dir, map_location=device)
        expected = (compression_ratio, rank, num_layers)
        actual = (
            student.compression_ratio,
            student.rank,
            student.num_layers,
        )
        if actual != expected:
            raise ValueError(
                f"Student cache architecture {actual} does not match requested "
                f"settings {expected}: {cache_dir}"
            )
        print(f"Studentをキャッシュから読み込みました: {cache_dir}")
        if not student.is_trained:
            print("警告: このStudentキャッシュは未学習です。生成品質は期待できません。")
    else:
        if cache_dir.exists() and any(cache_dir.iterdir()):
            raise RuntimeError(f"Student cache directory is incomplete: {cache_dir}")
        student = UltraCompactSpectralGPT(
            vocab_size=len(tokenizer),
            embed_dim=teacher.config.n_embd,
            compression_ratio=compression_ratio,
            rank=rank,
            num_layers=num_layers,
            init_embedding=teacher.get_input_embeddings().weight,
        ).to(device)
        student.save_pretrained(cache_dir)
        print(f"未学習Studentを初期化し、キャッシュしました: {cache_dir}")
        print("注意: 生成品質を上げるには、このStudentをteacherで蒸留学習して保存してください。")

    from huggingface_hub import snapshot_download

    teacher_cache_dir = snapshot_download(
        repo_id=model_name,
        local_files_only=True,
    )
    teacher_weight_bytes = get_model_weight_size_bytes(teacher_cache_dir)
    student_weight_bytes = get_model_weight_size_bytes(cache_dir)
    size_ratio = student_weight_bytes / teacher_weight_bytes
    print(
        "\n[ディスク上の重みサイズ] "
        f"Teacher: {teacher_weight_bytes / (1024**2):.2f} MiB | "
        f"Student: {student_weight_bytes / (1024**2):.2f} MiB"
    )
    print(
        f"Student / Teacher: {size_ratio * 100:.1f}% "
        f"| 圧縮による削減率: {(1.0 - size_ratio) * 100:.1f}% "
        "(config/tokenizer除外)"
    )

    return teacher, student


@torch.inference_mode()
def prompt_test(teacher, student, tokenizer=None, max_new_tokens=50, eval_samples=100):
    if tokenizer is None:
        tokenizer = T5Tokenizer.from_pretrained("rinna/japanese-gpt2-small")
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be at least 1")
    if eval_samples < 1:
        raise ValueError("eval_samples must be at least 1")
    if len(tokenizer) != student.vocab_size:
        raise ValueError(
            f"Tokenizer vocabulary ({len(tokenizer)}) does not match "
            f"student vocabulary ({student.vocab_size})"
        )

    prompt = input("入力: ")
    if not prompt.strip():
        raise ValueError("入力プロンプトが空です。")

    prompt_ids = tokenizer(
        prompt,
        return_tensors="pt",
        add_special_tokens=False,
    ).input_ids
    if prompt_ids.shape[1] == 0:
        raise ValueError("入力からトークンを生成できませんでした。")
    teacher_device = next(teacher.parameters()).device
    student_device = next(student.parameters()).device
    teacher_input = prompt_ids.to(teacher_device)
    student_input = prompt_ids.to(student_device)

    teacher.eval()
    student.eval()
    metrics = evaluate_degradation(teacher, student, prompt_ids[:, -128:])
    print("\n性能劣化指標 (入力プロンプトの最大128トークン):")
    if metrics["teacher_perplexity"] is not None:
        print(
            f"  Perplexity: teacher={metrics['teacher_perplexity']:.2f}, "
            f"student={metrics['student_perplexity']:.2f}, "
            f"増加率={metrics['perplexity_increase_pct']:+.1f}%"
        )
    else:
        print("  Perplexity: 評価には2トークン以上必要です")
    print(f"  入力中のtop-1一致率: {metrics['top1_agreement_pct']:.1f}%")
    print(f"  入力中の平均KL(teacher || student): {metrics['mean_kl_teacher_to_student']:.4f} nats")
    print(f"  次token top-1一致率: {metrics['next_token_agreement_pct']:.1f}%")
    print(f"  次token KL(teacher || student): {metrics['next_token_kl_teacher_to_student']:.4f} nats")
    if not student.is_trained:
        print("  注意: studentは未学習です。容量設定だけではこの劣化は解消しません。")

    eos_token_id = getattr(tokenizer, "eos_token_id", None)
    special_token_ids = set(getattr(tokenizer, "all_special_ids", []))
    suppressed_token_ids = sorted(
        token_id
        for token_id in special_token_ids
        if token_id != eos_token_id and 0 <= token_id < student.vocab_size
    )
    student_tokens = student.stream_generate_o1(
        student_input,
        max_new_tokens=max_new_tokens,
        temperature=0.0,
        suppress_token_ids=suppressed_token_ids,
    )
    teacher_cache = None
    teacher_tokens = []
    student_generated = []
    teacher_done = False
    student_done = False

    def decode_piece(token_id):
        text = tokenizer.decode([token_id], skip_special_tokens=True)
        if text:
            return text
        token = tokenizer.convert_ids_to_tokens(token_id)
        return f"<{token}>"

    print("生成トークンをstepごとに表示します:")
    for step in range(max_new_tokens):
        if not teacher_done:
            teacher_output = teacher(
                input_ids=teacher_input,
                cache=teacher_cache,
                use_cache=True,
            )
            teacher_cache = teacher_output.cache
            teacher_logits = teacher_output.logits[:, -1, :].clone()
            if suppressed_token_ids:
                teacher_logits[:, suppressed_token_ids] = float("-inf")
            teacher_token = teacher_logits.argmax(dim=-1, keepdim=True)
            teacher_input = teacher_token
            teacher_tokens.append(teacher_token.item())
            teacher_done = eos_token_id is not None and teacher_token.item() == eos_token_id

        if not student_done:
            try:
                student_token = next(student_tokens)
                student_generated.append(student_token.item())
                student_done = eos_token_id is not None and student_token.item() == eos_token_id
            except StopIteration:
                student_done = True

        if teacher_done and student_done:
            break

        teacher_piece = (
            decode_piece(teacher_tokens[-1])
            if teacher_tokens and not teacher_done
            else "<eos>"
        )
        student_piece = (
            decode_piece(student_generated[-1])
            if student_generated and not student_done
            else "<eos>"
        )
        print(f"[{step + 1:02d}] teacher: {teacher_piece!r} | student: {student_piece!r}", flush=True)

    print("\nTeacher: " + tokenizer.decode(teacher_tokens, skip_special_tokens=True))
    print("Student: " + tokenizer.decode(student_generated, skip_special_tokens=True))

    training_metadata = student.distillation_metadata or {}
    validation_texts = load_validation_texts(
        max_samples=eval_samples,
        skip_samples=training_metadata.get("train_text_count", 120),
    )
    validation_metrics = evaluate_degradation_dataset(
        teacher,
        student,
        tokenizer,
        validation_texts,
    )
    print(
        f"\n広域検証 ({validation_metrics['num_texts']}文書, "
        f"{validation_metrics['num_tokens']} target tokens):"
    )
    print(
        f"  Perplexity: teacher={validation_metrics['teacher_perplexity']:.2f}, "
        f"student={validation_metrics['student_perplexity']:.2f}, "
        f"増加率={validation_metrics['perplexity_increase_pct']:+.1f}%"
    )
    print(f"  入力中のtop-1一致率: {validation_metrics['top1_agreement_pct']:.1f}%")
    print(
        "  入力中の平均KL(teacher || student): "
        f"{validation_metrics['mean_kl_teacher_to_student']:.4f} nats"
    )
    print(
        f"  次token top-1一致率: "
        f"{validation_metrics['next_token_agreement_pct']:.1f}%"
    )
    print(
        "  次token KL(teacher || student): "
        f"{validation_metrics['next_token_kl_teacher_to_student']:.4f} nats"
    )
    return {"prompt": metrics, "validation": validation_metrics}


# ==========================================
# 8. メイン実行フロー
# ==========================================
def runit2():
    def get_model_size_mb(model):
        p_size = sum(p.nelement() * p.element_size() for p in model.parameters())
        b_size = sum(b.nelement() * b.element_size() for b in model.buffers())
        return (p_size + b_size) / (1024**2)

    t_mb = get_model_size_mb(teacher)
    print(f"Teacher サイズ: {t_mb:.2f} MB | Student (FP32) サイズ: {get_model_size_mb(student):.2f} MB")

    all_texts = load_training_texts(max_samples=120)
    train_texts = all_texts[:100]
    eval_texts = all_texts[100:]

    ppl_before = evaluate_perplexity(student, tokenizer, eval_texts, device)
    print(f"\n[蒸留前] テスト Perplexity: {ppl_before:.2f}")

    optimizer = torch.optim.AdamW(student.parameters(), lr=2e-3)
    temperature = 2.0
    epochs = 6

    print("\n--- 知識蒸留 (Knowledge Distillation) 開始 ---")
    student.train()
    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        for text in train_texts:
            inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128).input_ids.to(device)
            if inputs.shape[1] < 2:
                continue

            with torch.no_grad():
                teacher_logits = teacher(inputs).logits

            student_logits = student(inputs)
            kd_loss = F.kl_div(
                F.log_softmax(student_logits / temperature, dim=-1),
                F.softmax(teacher_logits / temperature, dim=-1),
                reduction="batchmean",
            ) * (temperature ** 2)
            ce_loss = F.cross_entropy(
                student_logits[:, :-1, :].reshape(-1, student_logits.size(-1)),
                inputs[:, 1:].reshape(-1),
            )
            loss = 0.7 * kd_loss + 0.3 * ce_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        print(f"Epoch {epoch}/{epochs} | Avg Loss: {total_loss / len(train_texts):.4f}")

    ppl_after = evaluate_perplexity(student, tokenizer, eval_texts, device)
    print(f"\n[蒸留後 FP32] テスト Perplexity: {ppl_after:.2f}")

    student.eval()
    if device.type == "cuda":
        student.half()
        student.apply_mixed_quantization()
        ppl_quant = evaluate_perplexity(student, tokenizer, eval_texts, device)
        s_mb_quant = get_model_size_mb(student)
        print(f"[ミックス量子化後] サイズ: {s_mb_quant:.2f} MB (Teacherの {s_mb_quant/t_mb*100:.1f}%) | Perplexity: {ppl_quant:.2f}")
    else:
        print("※CPU環境のためFP16/INT8量子化ステップをスキップしました。")

    prompt_text = "人工知能の計算効率を飛躍的に高めるため、"
    prompt_ids = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False).input_ids.to(device)

    print("\n--- Top-K / Top-P / Repetition Penalty による生成テスト ---")
    t0 = time.time()
    out_ids = student.generate_o1(
        prompt_ids,
        max_new_tokens=50,
        temperature=0.8,
        top_k=40,
        top_p=0.9,
        repetition_penalty=1.15
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.time() - t0
    print(f"生成時間: {elapsed*1000:.1f} ms")
    print(f"出力結果: {tokenizer.decode(out_ids[0], skip_special_tokens=True)}")

    needle_in_a_haystack_test(student, tokenizer, device, haystack_tokens=2048)


if __name__ == "__main__":
    teacher, student = runit()
    prompt_test(teacher, student)
