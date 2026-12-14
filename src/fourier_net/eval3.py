import time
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
# 2. 出力層のボトルネック解消 (SVD低ランク分解 + INT8量子化)
# ==========================================
class QuantizedLowRankSpectralHead(nn.Module):
    def __init__(self, comp_dim, vocab_size, rank=64, init_dct_embed=None):
        super().__init__()
        self.proj_down = nn.Linear(comp_dim, rank, bias=False)
        self.proj_up = nn.Linear(rank, vocab_size, bias=False)

        # DCT圧縮済みEmbeddingから特異値分解(SVD)で上位rank成分を初期値として移植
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
        self.register_buffer("weight_int8", torch.zeros((vocab_size, rank), dtype=torch.int8), persistent=False)
        self.register_buffer("weight_scale", torch.ones((vocab_size, 1), dtype=torch.float16), persistent=False)

    def quantize_to_int8(self):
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
# 3. マルチスケール減衰 (Multi-Head Decay) 付き周波数ブロック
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

        # ヘッドごとに短期記憶(減衰速い)〜長期記憶(減衰遅い)を割り当て
        slopes = torch.linspace(0.1, 4.0, num_heads)
        self.decay_logits = nn.Parameter(slopes.unsqueeze(1).expand(num_heads, self.head_dim).reshape(-1))
        self.token_scale = nn.Parameter(torch.ones(comp_dim) * 0.3)

        # ブロック巡回行列 ＋ 動的窓関数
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
# 4. 超軽量・量子化対応 周波数GPTモデル
# ==========================================
class UltraCompactSpectralGPT(nn.Module):
    def __init__(self, teacher_model, compression_ratio=0.5, rank=64, num_layers=4):
        super().__init__()
        with torch.no_grad():
            t_wte = teacher_model.transformer.wte.weight.data
            vocab_size, embed_dim = t_wte.shape
            self.comp_dim = int(embed_dim * compression_ratio)
            dct_wte = dct_1d(t_wte)[..., :self.comp_dim].clone()

        self.freq_embed = nn.Parameter(dct_wte)
        self.blocks = nn.ModuleList([
            MultiScaleSpectralBlock(self.comp_dim, num_heads=8, num_blocks=4)
            for _ in range(num_layers)
        ])
        self.lm_head = QuantizedLowRankSpectralHead(
            self.comp_dim, vocab_size, rank=rank, init_dct_embed=dct_wte
        )

    def forward(self, idx):
        x = self.freq_embed[idx]
        for block in self.blocks:
            x = block.forward_parallel(x)
        return self.lm_head(x)

    @torch.no_grad()
    def generate_o1(self, prompt_ids, max_new_tokens=40):
        B = prompt_ids.shape[0]
        device = prompt_ids.device
        dtype = self.freq_embed.dtype

        states = [torch.zeros(B, self.comp_dim, device=device, dtype=dtype) for _ in range(len(self.blocks))]
        for t in range(prompt_ids.shape[1]):
            x_t = self.freq_embed[prompt_ids[:, t]]
            for i, block in enumerate(self.blocks):
                x_t, states[i] = block.forward_recurrent(x_t, states[i])

        generated = [prompt_ids]
        for _ in range(max_new_tokens):
            logits = self.lm_head(x_t)
            next_token = torch.argmax(logits, dim=-1, keepdim=True)
            generated.append(next_token)

            x_t = self.freq_embed[next_token.squeeze(-1)]
            for i, block in enumerate(self.blocks):
                x_t, states[i] = block.forward_recurrent(x_t, states[i])

        return torch.cat(generated, dim=1)


# ==========================================
# 5. 実行スクリプト（蒸留 -> 量子化 -> O(1)推論検証）
# ==========================================
def runit():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用デバイス: {device}")

    model_name = "rinna/japanese-gpt2-small"
    print(f"Teacherモデル ({model_name}) をロード中...")
    tokenizer = T5Tokenizer.from_pretrained(model_name)
    teacher = AutoModelForCausalLM.from_pretrained(model_name).to(device)
    teacher.eval()

    student = UltraCompactSpectralGPT(teacher, compression_ratio=0.5, rank=128, num_layers=8).to(device)

    def get_model_size_mb(model):
        p_size = sum(p.nelement() * p.element_size() for p in model.parameters())
        b_size = sum(b.nelement() * b.element_size() for b in model.buffers())
        return (p_size + b_size) / (1024**2)

    t_mb = get_model_size_mb(teacher)
    s_mb_fp32 = get_model_size_mb(student)
    print(f"\n[モデルサイズ比較]")
    print(f"Teacher (rinna-gpt2-small): {t_mb:.2f} MB")
    print(f"Student (圧縮＋低ランクFP32): {s_mb_fp32:.2f} MB (約 {s_mb_fp32/t_mb*100:.1f}%)")

    jp_corpus = [
        "人工知能の計算効率を高めるために、フーリエ変換や離散コサイン変換を用いた周波数領域での演算が注目されています。",
        "出力層の行列を低ランク分解し、さらにINT8量子化を組み合わせることで、メモリ使用量を劇的に削減できます。",
        "マルチスケール減衰を導入すると、短期的な文法の繋がりと長期的な文脈の両方を同時に記憶できるようになります。",
    ] * 12

    optimizer = torch.optim.AdamW(student.parameters(), lr=1.5e-3)
    temperature = 2.0

    print("\n--- 知識蒸留 (Knowledge Distillation) 開始 ---")
    student.train()
    for epoch in range(1, 21):
        total_loss = 0
        for text in jp_corpus:
            inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=64).input_ids.to(device)
            if inputs.shape[1] < 2:
                continue

            with torch.no_grad():
                teacher_logits = teacher(inputs).logits

            student_logits = student(inputs)
            kd_loss = F.kl_div(
                F.log_softmax(student_logits / temperature, dim=-1),
                F.softmax(teacher_logits / temperature, dim=-1),
                reduction="batchmean",
            ) * (temperature**2)
            ce_loss = F.cross_entropy(
                student_logits[:, :-1, :].reshape(-1, student_logits.size(-1)),
                inputs[:, 1:].reshape(-1),
            )
            loss = 0.7 * kd_loss + 0.3 * ce_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        if epoch % 5 == 0:
            print(f"Epoch {epoch:2d} | Loss: {total_loss / len(jp_corpus):.4f}")

    # 推論用のハイブリッド量子化 (FP16 + INT8出力層)
    student.eval()
    if device.type == "cuda":
        student.half()
        student.lm_head.quantize_to_int8()

    s_mb_quant = get_model_size_mb(student)
    print(f"\n[量子化完了後のStudentサイズ]")
    print(f"Student (FP16 + INT8出力層): {s_mb_quant:.2f} MB (元のTeacherの {s_mb_quant/t_mb*100:.1f}% に圧縮！)")

    # O(1) 再帰推論テスト
    prompt_text = "人工知能の計算効率を高めるために、"
    prompt_ids = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
    t0 = time.time()
    out_ids = student.generate_o1(prompt_ids, max_new_tokens=45)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.time() - t0
    generated_text = tokenizer.decode(out_ids[0], skip_special_tokens=True)
    print(f"\n--- 量子化済み O(1) 再帰推論の結果 ({elapsed*1000:.1f} ms) ---")
    print(f"出力: {generated_text}")

if __name__ == "main":
    runit()
