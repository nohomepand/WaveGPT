import math
import time
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GPT2LMHeadModel, T5Tokenizer
from transformers.cache_utils import Cache


def _daubechies_coeffs(wavelet: str = "haar") -> Tuple[torch.Tensor, torch.Tensor]:
    name = wavelet.lower()
    if name == "haar":
        s2 = math.sqrt(2.0)
        h_lo = torch.tensor([1.0 / s2, 1.0 / s2], dtype=torch.float64)
        h_hi = torch.tensor([1.0 / s2, -1.0 / s2], dtype=torch.float64)
        return h_lo, h_hi

    if name in ("db2", "daubechies2"):
        denom = 4.0 * math.sqrt(2.0)
        c0 = (1.0 + math.sqrt(3.0)) / denom
        c1 = (3.0 + math.sqrt(3.0)) / denom
        c2 = (3.0 - math.sqrt(3.0)) / denom
        c3 = (1.0 - math.sqrt(3.0)) / denom
        h_lo = torch.tensor([c0, c1, c2, c3], dtype=torch.float64)
        h_hi = torch.tensor([c3, -c2, c1, -c0], dtype=torch.float64)
        return h_lo, h_hi

    raise ValueError(f"Unsupported wavelet '{wavelet}'. Use 'haar' or 'db2'.")


def build_orthogonal_dwt_matrix(
    dim: int,
    levels: Optional[int] = None,
    wavelet: str = "haar",
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    if dim <= 0:
        raise ValueError(f"dim must be positive, got {dim}.")
    max_levels = 0
    current_dim = dim
    while current_dim % 2 == 0:
        max_levels += 1
        current_dim //= 2
    if levels is None:
        levels = max_levels
    if levels < 0 or levels > max_levels:
        raise ValueError(f"levels must be in [0, {max_levels}], got {levels}.")

    h_lo, h_hi = _daubechies_coeffs(wavelet)
    tap = h_lo.numel()

    full_mat = torch.eye(dim, dtype=torch.float64)
    h_lo64 = h_lo.to(torch.float64)
    h_hi64 = h_hi.to(torch.float64)

    detail_blocks = []
    current_approx = full_mat

    for _ in range(levels):
        curr_dim = current_approx.shape[0]
        if curr_dim < 2 or curr_dim % 2 != 0:
            break
        step_mat = torch.zeros((curr_dim, curr_dim), dtype=torch.float64)
        half = curr_dim // 2
        for k in range(half):
            center = 2 * k
            for t in range(tap):
                idx = (center + t) % curr_dim
                step_mat[k, idx] += h_lo64[t]
                step_mat[half + k, idx] += h_hi64[t]

        transformed = step_mat @ current_approx
        current_approx = transformed[:half, :]
        detail_blocks.append(transformed[half:, :])

    ordered_blocks = [current_approx] + list(reversed(detail_blocks))
    return torch.cat(ordered_blocks, dim=0).to(device=device, dtype=dtype)


class WaveletCompressedLM(nn.Module):
    """Run a pretrained GPT-2 with its residual stream expressed in wavelet coordinates."""

    dwt_matrix: torch.Tensor

    def __init__(
        self,
        pretrained_model: GPT2LMHeadModel,
        wavelet: str = "haar",
        dwt_levels: Optional[int] = None,
    ):
        super().__init__()
        self.model = pretrained_model
        self.hidden_dim = pretrained_model.config.n_embd
        if dwt_levels is None:
            dwt_levels = 0
            current_dim = self.hidden_dim
            while current_dim % 2 == 0:
                dwt_levels += 1
                current_dim //= 2
        self.dwt_levels = dwt_levels
        dwt_mat = build_orthogonal_dwt_matrix(
            dim=self.hidden_dim,
            levels=dwt_levels,
            wavelet=wavelet,
            device=next(pretrained_model.parameters()).device,
            dtype=torch.float32,
        )
        self.register_buffer("dwt_matrix", dwt_mat, persistent=False)
        self._hook_handles = []

        # Keep GPT-2's nonlinear blocks unchanged, converting at each block boundary.
        transformer = pretrained_model.transformer
        self._hook_handles.extend(
            [
                transformer.wte.register_forward_hook(self._to_wavelet_hook),
                transformer.wpe.register_forward_hook(self._to_wavelet_hook),
                transformer.drop.register_forward_pre_hook(self._to_hidden_hook),
                transformer.drop.register_forward_hook(self._to_wavelet_hook),
            ]
        )
        for block in transformer.h:
            self._hook_handles.append(block.register_forward_pre_hook(self._to_hidden_hook))
            self._hook_handles.append(block.register_forward_hook(self._to_wavelet_hook))
        self._hook_handles.append(
            transformer.ln_f.register_forward_pre_hook(self._to_hidden_hook)
        )

    def _to_wavelet(self, hidden: torch.Tensor) -> torch.Tensor:
        matrix = self.dwt_matrix.to(device=hidden.device, dtype=hidden.dtype)
        return hidden @ matrix.T

    def _to_hidden(self, coefficients: torch.Tensor) -> torch.Tensor:
        matrix = self.dwt_matrix.to(device=coefficients.device, dtype=coefficients.dtype)
        return coefficients @ matrix

    def _to_wavelet_hook(self, module: nn.Module, inputs: tuple, output: torch.Tensor) -> torch.Tensor:
        return self._to_wavelet(output)

    def _to_hidden_hook(self, module: nn.Module, inputs: tuple) -> tuple:
        return (self._to_hidden(inputs[0]), *inputs[1:])

    def forward_parallel(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model(input_ids=input_ids, use_cache=False).logits

    def forward_recurrent_step(
        self,
        token_ids: torch.Tensor,
        states: Optional[Cache] = None,
    ) -> Tuple[torch.Tensor, Optional[Cache]]:
        if token_ids.dim() == 1:
            token_ids = token_ids.unsqueeze(1)
        if token_ids.dim() != 2 or token_ids.shape[1] != 1:
            raise ValueError("token_ids must have shape [batch] or [batch, 1].")
        output = self.model(
            input_ids=token_ids,
            cache=states,
            use_cache=True,
            logits_to_keep=1,
        )
        return output.logits[:, -1, :], output.cache

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.forward_parallel(input_ids)


def apply_sampling_filters(
    logits: torch.Tensor,
    temperature: float = 0.8,
    top_k: int = 40,
    top_p: float = 0.9,
    repetition_penalty: float = 1.15,
    generated_ids: Optional[List[int]] = None,
) -> torch.Tensor:
    # logits: [V]
    scaled = logits.float()
    if repetition_penalty != 1.0 and generated_ids:
        unique_ids = torch.tensor(list(set(generated_ids)), device=scaled.device, dtype=torch.long)
        valid_ids = unique_ids[(unique_ids >= 0) & (unique_ids < scaled.numel())]
        if valid_ids.numel() > 0:
            scores = scaled[valid_ids]
            scaled[valid_ids] = torch.where(
                scores > 0, scores / repetition_penalty, scores * repetition_penalty
            )

    if temperature <= 0.0:
        return F.one_hot(torch.argmax(scaled), num_classes=scaled.numel()).to(dtype=torch.float32)

    scaled = scaled / max(temperature, 1e-5)

    if top_k > 0 and top_k < scaled.numel():
        top_vals, _ = torch.topk(scaled, k=top_k)
        threshold = top_vals[-1]
        scaled = torch.where(scaled < threshold, torch.full_like(scaled, float("-inf")), scaled)

    probs = F.softmax(scaled, dim=-1)

    if 0.0 < top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        keep_mask = cum_probs <= top_p
        keep_mask[..., 0] = True
        filtered_probs = torch.where(keep_mask, sorted_probs, torch.zeros_like(sorted_probs))
        prob_sum = filtered_probs.sum()
        if prob_sum > 0:
            filtered_probs = filtered_probs / prob_sum
            restored = torch.zeros_like(probs)
            restored.scatter_(-1, sorted_idx, filtered_probs)
            probs = restored

    return probs


@torch.no_grad()
def predict_next_tokens(
    model: WaveletCompressedLM,
    tokenizer: T5Tokenizer,
    prompt: str,
    device: torch.device,
    top_n: int = 10,
) -> Tuple[torch.Tensor, Cache]:
    model.eval()
    enc = tokenizer(prompt, return_tensors="pt")
    input_ids = enc["input_ids"].to(device)

    states = None
    next_logits: Optional[torch.Tensor] = None
    for t in range(input_ids.shape[1]):
        next_logits, states = model.forward_recurrent_step(input_ids[:, t], states)

    if input_ids.shape[1] == 0 or next_logits is None or states is None:
        raise ValueError("prompt must encode to at least one token.")
    probs = F.softmax(next_logits[0].float(), dim=-1)
    top_probs, top_ids = torch.topk(probs, k=top_n)

    print(f"=== Next Token Prediction: '{prompt}' ===")
    for rank, (tok_id, p) in enumerate(zip(top_ids.tolist(), top_probs.tolist()), start=1):
        piece = tokenizer.decode([tok_id], clean_up_tokenization_spaces=False)
        print(f"  {rank:2d}. id={tok_id:6d} | prob={p:.4f} | token={repr(piece)}")

    return next_logits[0], states


@torch.no_grad()
def generate_recurrent(
    model: WaveletCompressedLM,
    tokenizer: T5Tokenizer,
    prompt: str,
    device: torch.device,
    max_new_tokens: int = 30,
    temperature: float = 0.8,
    top_k: int = 40,
    top_p: float = 0.9,
    repetition_penalty: float = 1.15,
) -> str:
    model.eval()
    enc = tokenizer(prompt, return_tensors="pt")
    prompt_ids = enc["input_ids"][0].tolist()
    if not prompt_ids:
        return ""

    states = None
    logits_step: Optional[torch.Tensor] = None
    for tid in prompt_ids:
        t_tensor = torch.tensor([tid], device=device, dtype=torch.long)
        logits_step, states = model.forward_recurrent_step(t_tensor, states)

    if logits_step is None or states is None:
        raise RuntimeError("The prompt did not produce model logits and cache.")
    generated_ids: List[int] = list(prompt_ids)
    curr_logits = logits_step[0]

    for _ in range(max_new_tokens):
        probs = apply_sampling_filters(
            logits=curr_logits,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            generated_ids=generated_ids,
        )
        next_id = int(torch.multinomial(probs, num_samples=1).item())
        generated_ids.append(next_id)

        if tokenizer.eos_token_id is not None and next_id == tokenizer.eos_token_id:
            break

        next_tensor = torch.tensor([next_id], device=device, dtype=torch.long)
        logits_step, states = model.forward_recurrent_step(next_tensor, states)
        curr_logits = logits_step[0]

    decoded = tokenizer.decode(generated_ids, clean_up_tokenization_spaces=False)
    if not isinstance(decoded, str):
        raise TypeError("Tokenizer.decode must return a string for a list of token IDs.")
    return decoded


@torch.no_grad()
def evaluate_model(
    model: WaveletCompressedLM,
    ref_gpt2: GPT2LMHeadModel,
    tokenizer: T5Tokenizer,
    prompts: List[str],
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    ref_gpt2.eval()

    max_par_rec_diff = 0.0
    entropies: List[float] = []
    kl_divs: List[float] = []
    step_latencies_ms: List[float] = []

    for text in prompts:
        ids = tokenizer(text, return_tensors="pt")["input_ids"].to(device)
        if ids.shape[1] < 2:
            continue

        # 1. 並列と再帰の数値一致確認
        par_logits = model.forward_parallel(ids)
        states = None
        rec_logits = None
        for t in range(ids.shape[1]):
            t0 = time.perf_counter()
            rec_logits, states = model.forward_recurrent_step(ids[:, t], states)
            if device.type == "cuda":
                torch.cuda.synchronize()
            step_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        if rec_logits is None:
            raise RuntimeError("The input sequence did not produce model logits.")
        diff = (par_logits[:, -1, :] - rec_logits).abs().max().item()
        max_par_rec_diff = max(max_par_rec_diff, diff)

        # 2. 次トークン分布のエントロピー
        p_wavelet = F.softmax(rec_logits[0].float(), dim=-1).clamp_min(1e-12)
        entropy = -(p_wavelet * torch.log(p_wavelet)).sum().item()
        entropies.append(entropy)

        # 3. 元 rinna/japanese-gpt2-small 次トークン分布との KL ダイバージェンス
        ref_logits_last = ref_gpt2(ids).logits[0, -1, :].float()
        log_p_wavelet = torch.log_softmax(rec_logits[0].float(), dim=-1)
        log_p_ref = torch.log_softmax(ref_logits_last, dim=-1)
        kl = F.kl_div(log_p_wavelet, log_p_ref, log_target=True, reduction="sum").item()
        kl_divs.append(kl)

    return {
        "max_parallel_vs_recurrent_diff": max_par_rec_diff,
        "mean_next_token_entropy": sum(entropies) / max(len(entropies), 1),
        "mean_kl_vs_gpt2_last_token": sum(kl_divs) / max(len(kl_divs), 1),
        "mean_step_latency_ms": sum(step_latencies_ms) / max(len(step_latencies_ms), 1),
    }


def _save_model_cache(
    model: GPT2LMHeadModel,
    tokenizer: T5Tokenizer,
    model_name: str,
    cache_dir: Path,
) -> None:
    cache_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=f".{cache_dir.name}-tmp-", dir=cache_dir.parent
    ) as temporary_dir:
        model.save_pretrained(temporary_dir, safe_serialization=True)
        tokenizer.save_pretrained(temporary_dir)
        (Path(temporary_dir) / ".complete").write_text(
            model_name, encoding="utf-8"
        )
        Path(temporary_dir).rename(cache_dir)


def _load_or_create_model_cache(
    model_name: str, cache_dir: Path
) -> Tuple[GPT2LMHeadModel, T5Tokenizer]:
    completion_marker = cache_dir / ".complete"
    if cache_dir.exists():
        if (
            not cache_dir.is_dir()
            or not completion_marker.is_file()
            or completion_marker.read_text(encoding="utf-8") != model_name
        ):
            raise RuntimeError(
                f"Model cache at '{cache_dir}' is incomplete or invalid. "
                "Remove that directory and run again to recreate it."
            )
        print(f"モデルキャッシュから読み込み中: {cache_dir}")
        tokenizer = T5Tokenizer.from_pretrained(cache_dir, local_files_only=True)
        model = GPT2LMHeadModel.from_pretrained(cache_dir, local_files_only=True)
        return model, tokenizer

    print(f"モデル ({model_name}) を取得しキャッシュを作成中...")
    tokenizer = T5Tokenizer.from_pretrained(model_name)
    model = GPT2LMHeadModel.from_pretrained(model_name)
    _save_model_cache(model, tokenizer, model_name, cache_dir)
    print(f"モデルキャッシュを保存しました: {cache_dir}")
    return model, tokenizer


def runit():
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_name = "rinna/japanese-gpt2-small"
    cache_dir = (
        Path(__file__).resolve().parents[2]
        / "data"
        / "wavelet_lm"
        / "rinna-japanese-gpt2-small"
    )
    ref_model, tokenizer = _load_or_create_model_cache(model_name, cache_dir)
    ref_model = ref_model.to(device)
    ref_model.eval()

    wavelet_lm = WaveletCompressedLM(
        pretrained_model=ref_model,
        wavelet="haar",
    ).to(device)

    sample_prompts = [
        "吾輩は猫である。",
        "今日の天気は晴れで、",
        "日本語の自然言語処理では、",
    ]

    # 1. Next Token 推論
    predict_next_tokens(wavelet_lm, tokenizer, sample_prompts[0], device, top_n=10)

    # 2. サンプリング生成テスト
    print("\n=== Recurrent Sampling Generation ===")
    for p in sample_prompts:
        out_text = generate_recurrent(
            model=ref_model, #wavelet_lm,
            tokenizer=tokenizer,
            prompt=p,
            device=device,
            max_new_tokens=25,
            temperature=0.8,
            top_k=40,
            top_p=0.9,
            repetition_penalty=1.15,
        )
        print(f"Prompt : {p}")
        print(f"Output : {out_text}\n")

    # 3. 評価メトリクス
    metrics = evaluate_model(wavelet_lm, ref_model, tokenizer, sample_prompts, device)
    print("=== Evaluation Metrics ===")
    for k, v in metrics.items():
        print(f"  {k}: {v:.6f}")

    while True:
        raw = text = input("> ")
        out_text = ""
        for _ in range(3):
            out_text = generate_recurrent(
                model=wavelet_lm,
                tokenizer=tokenizer,
                prompt=text,
                device=device,
                max_new_tokens=10,
                temperature=0.8,
                top_k=40,
                top_p=0.9,
                repetition_penalty=1.15,
            )
            text += out_text
            print(out_text)
        print(f"Prompt : {raw}")
        print(f"Output : {out_text}\n")
