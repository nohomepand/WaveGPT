"""Long-form naturalness/coherence indicators for SpectralLMV2 checkpoints.

Loss alone does not distinguish structured natural text from fluent-looking
noise.  This evaluates fixed prompts with greedy and sampled generation and
records repetition, diversity, predictive entropy, sentence shape, and
attention distance/concentration.  It is an indicator suite, not a claim
that any single metric equals human-judged coherence.
"""
import argparse
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from real_compare import make_model, ROOT, OUT  # noqa: E402
from fourier_net import eval8  # noqa: E402
from fourier_net.tokenizers.text import TextEncoder  # noqa: E402

PROMPTS = [
    "東京都は日本の首都であり、",
    "人工知能の研究では、",
    "日本語の文章を書くときには、",
    "海の近くにある小さな町では、",
]


def ngram_stats(ids, n):
    grams = [tuple(ids[i:i + n]) for i in range(max(0, len(ids) - n + 1))]
    if not grams:
        return {"distinct_ratio": 0.0, "repeated_fraction": 0.0}
    counts = Counter(grams)
    return {
        "distinct_ratio": len(counts) / len(grams),
        "repeated_fraction": sum(c - 1 for c in counts.values()) / len(grams),
    }



def _content_words(text):
    """Kanji/kana content-word proxy: runs of >=2 kanji or >=3 katakana."""
    return re.findall(r"[\u4e00-\u9fff]{2,}|[\u30a0-\u30ff]{3,}", text)


def _char_ngram_cosine(a, b, n=3):
    def grams(t):
        t = re.sub(r"\s+", "", t)
        return Counter(t[i:i+n] for i in range(max(0, len(t)-n+1)))
    ga, gb = grams(a), grams(b)
    if not ga or not gb:
        return 0.0
    dot = sum(ga[g]*gb[g] for g in ga.keys() & gb.keys())
    norm = math.sqrt(sum(v*v for v in ga.values()) * sum(v*v for v in gb.values()))
    return dot / norm if norm else 0.0


def semantic_metrics(text, prompt=""):
    """Proxy metrics for semantic continuity of generated text.

    No external embedding model: adjacent-sentence character-ngram cosine,
    content-word overlap between neighbouring sentences, prompt keyword
    retention, and topic drift from first to last sentence.  These reward
    staying on topic without verbatim repetition (read together with
    distinct-n / repeated-trigram, which punish copying).
    """
    sentences = [s.strip() for s in re.split(r"[。！？\n]", text) if len(s.strip()) >= 4]
    if len(sentences) < 2:
        return {"sentence_count_semantic": len(sentences),
                "adjacent_sentence_cosine": 0.0,
                "adjacent_content_overlap": 0.0,
                "topic_drift_cosine": 0.0,
                "prompt_keyword_retention": 0.0}
    adj_cos = [_char_ngram_cosine(sentences[i], sentences[i+1])
               for i in range(len(sentences)-1)]
    overlaps = []
    for i in range(len(sentences)-1):
        wa, wb = set(_content_words(sentences[i])), set(_content_words(sentences[i+1]))
        overlaps.append(len(wa & wb) / len(wa | wb) if wa | wb else 0.0)
    prompt_words = set(_content_words(prompt))
    gen_words = set(_content_words(text))
    return {
        "sentence_count_semantic": len(sentences),
        "adjacent_sentence_cosine": sum(adj_cos) / len(adj_cos),
        "adjacent_content_overlap": sum(overlaps) / len(overlaps),
        "topic_drift_cosine": _char_ngram_cosine(sentences[0], sentences[-1]),
        "prompt_keyword_retention": (
            len(prompt_words & gen_words) / len(prompt_words) if prompt_words else 0.0),
    }


@torch.no_grad()
def generate(model, tokenizer, prompt, max_new, temperature, top_k, seed,
             repetition_penalty=1.0, no_repeat_ngram=0):
    generator = torch.Generator(device=next(model.parameters()).device).manual_seed(seed)
    ids = [int(i) for i in tokenizer.encode(prompt)]
    ids = [i if 0 <= i < model.vocab_size else 1 for i in ids]
    states = model.init_states(1, next(model.parameters()).device)
    logits = None
    for pos, token_id in enumerate(ids):
        logits, states = model.step_recurrent(
            torch.tensor([token_id], device=next(model.parameters()).device), pos, states
        )
    generated, entropies, top_probs = [], [], []
    for offset in range(max_new):
        adjusted = logits[0].clone()
        if repetition_penalty != 1.0 and generated:
            seen = torch.tensor(sorted(set(generated)), device=adjusted.device)
            vals = adjusted[seen]
            adjusted[seen] = torch.where(
                vals > 0, vals / repetition_penalty, vals * repetition_penalty)
        if no_repeat_ngram > 1 and len(generated) >= no_repeat_ngram - 1:
            prefix = tuple(generated[-(no_repeat_ngram - 1):])
            banned = [generated[i + no_repeat_ngram - 1]
                      for i in range(len(generated) - no_repeat_ngram + 1)
                      if tuple(generated[i:i + no_repeat_ngram - 1]) == prefix]
            if banned:
                adjusted[torch.tensor(sorted(set(banned)), device=adjusted.device)] = float("-inf")
        probs = torch.softmax(adjusted, dim=-1)
        entropies.append(float(-(probs * probs.clamp_min(1e-12).log()).sum()))
        top_probs.append(float(probs.max()))
        if temperature <= 0:
            next_id = int(torch.argmax(adjusted))
        else:
            scaled = adjusted / temperature
            threshold = torch.topk(scaled, min(top_k, scaled.numel())).values[-1]
            scaled = scaled.masked_fill(scaled < threshold, float("-inf"))
            next_id = int(torch.multinomial(
                torch.softmax(scaled, dim=-1), 1, generator=generator
            ))
        generated.append(next_id)
        logits, states = model.step_recurrent(
            torch.tensor([next_id], device=next(model.parameters()).device), len(ids) + offset, states
        )
    decoder = tokenizer.getDecoder()
    text = decoder.decode(generated)
    sentences = [s for s in re.split(r"[。！？\n]", text) if s.strip()]
    return {
        "prompt": prompt,
        "text": text,
        "token_ids": generated,
        "mean_entropy_nats": sum(entropies) / len(entropies),
        "mean_top1_prob": sum(top_probs) / len(top_probs),
        "distinct_1": ngram_stats(generated, 1),
        "distinct_2": ngram_stats(generated, 2),
        "distinct_3": ngram_stats(generated, 3),
        "sentence_count": len(sentences),
        "mean_sentence_chars": (
            sum(len(s) for s in sentences) / len(sentences) if sentences else 0.0
        ),
        "replacement_char_fraction": text.count("\ufffd") / max(1, len(text)),
        "semantic": semantic_metrics(text, prompt),
    }


@torch.no_grad()
def attention_stats(model, tokenizer, prompt):
    """Attention distance/entropy for the last attention block, if present."""
    blocks = [b for b in model.blocks if getattr(b, "attention", None) is not None]
    if not blocks:
        return None
    block = blocks[-1]
    ids = torch.tensor([[int(i) for i in tokenizer.encode(prompt)]], device=next(model.parameters()).device)
    base = getattr(model, "base", model)
    if hasattr(base, "embedding_matrix"):
        x = F.embedding(ids, base.embedding_matrix()) + base.pos_embed[: ids.shape[1]].unsqueeze(0)
    else:
        x = model.embed(ids) + model.pos_embed[: ids.shape[1]].unsqueeze(0)
    for current in model.blocks:
        if current is block:
            h = current.norm1(x)
            u, v = current.in_proj(h).chunk(2, dim=-1)
            u = current.short_conv(u)
            y = v * F.silu(current.long_conv(u))
            x = x + current.out_proj(y)
            attn_in = current.norm_attn(x)
            attn_mod = current.attention
            split = getattr(attn_mod, "_split", None) or attn_mod._split_qkv
            q, k, _ = split(attn_in)
            positions = torch.arange(ids.shape[1], device=ids.device)
            q = eval8._apply_rope(q, positions)
            k = eval8._apply_rope(k, positions)
            if getattr(attn_mod, "q_norm", None) is not None:
                q = attn_mod.q_norm(q); k = attn_mod.k_norm(k)
            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(
                attn_mod.head_dim
            )
            dist = positions.unsqueeze(1) - positions.unsqueeze(0)
            if getattr(attn_mod, "multiscale", False):
                scores = scores - attn_mod.slopes.view(1,-1,1,1) * dist
            scores = scores.masked_fill(
                (dist < 0) | (dist >= attn_mod.window), float("-inf")
            )
            sink_mass = 0.0
            if getattr(attn_mod, "sink", False):
                sink = attn_mod.sink_logit.view(1,-1,1,1).expand(
                    scores.shape[0],-1,scores.shape[2],1)
                full = torch.softmax(torch.cat([scores,sink],dim=-1),dim=-1)
                sink_mass = float(full[..., -1].mean())
                attn = full[..., :-1][0]
            else:
                attn = torch.softmax(scores, dim=-1)[0]  # heads, query, key
            distances = (positions.unsqueeze(1) - positions.unsqueeze(0)).clamp_min(0)
            mean_distance = float((attn * distances).sum(-1).mean())
            entropy = float(
                -(attn * attn.clamp_min(1e-12).log()).sum(-1).mean()
            )
            # Ignore the first query, whose entropy is forced to zero.
            entropy_tail = float(
                -(attn[:, 1:] * attn[:, 1:].clamp_min(1e-12).log()).sum(-1).mean()
            )
            return {
                "mean_attention_distance": mean_distance,
                "mean_attention_entropy": entropy,
                "mean_attention_entropy_after_first": entropy_tail,
                "mean_max_attention_weight": float(attn.max(-1).values.mean()),
                "attention_to_first_token_mean": float(attn[:, :, 0].mean()),
                "attention_sink_mass_mean": sink_mass,
                "attention_mass_on_real_tokens": float(attn.sum(-1).mean()),
            }
        x = current(x)
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--tag", default="")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-new", type=int, default=192)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--data-dir", default=str(ROOT))
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument("--no-repeat-ngram", type=int, default=0)
    args = parser.parse_args()
    device = torch.device("cuda" if (args.device=="auto" and torch.cuda.is_available()) else args.device if args.device!="auto" else "cpu")
    if device.type=="cpu": torch.set_num_threads(1)

    data_dir = Path(args.data_dir); stats = json.loads((data_dir / "stats.json").read_text(encoding="utf-8"))
    tokenizer = TextEncoder.load(data_dir / "tokenizer.bundle" if (data_dir / "tokenizer.bundle").exists() else ROOT / "tokenizer.bundle")
    model = make_model(args.model, stats["vocab_size"]).to(device)
    suffix = f"_{args.tag}" if args.tag else ""
    ckpt = torch.load(
        OUT / f"{args.model}{suffix}_seed{args.seed}.pt", weights_only=False, map_location="cpu"
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    result = {
        "model": args.model,
        "tag": args.tag,
        "seed": args.seed,
        "max_new_tokens": args.max_new,
        "greedy": [
            generate(model, tokenizer, p, args.max_new, 0.0, 1, args.seed,
                     args.repetition_penalty, args.no_repeat_ngram)
            for p in PROMPTS
        ],
        "sampled_temp07_topk20": [
            generate(model, tokenizer, p, args.max_new, args.temperature, args.top_k, args.seed,
                     args.repetition_penalty, args.no_repeat_ngram)
            for p in PROMPTS
        ],
        "attention": [
            {"prompt": p, **(attention_stats(model, tokenizer, p) or {})}
            for p in PROMPTS
        ],
    }
    for mode in ("greedy", "sampled_temp07_topk20"):
        rows = result[mode]
        result[mode + "_summary"] = {
            "mean_entropy_nats": sum(r["mean_entropy_nats"] for r in rows) / len(rows),
            "mean_top1_prob": sum(r["mean_top1_prob"] for r in rows) / len(rows),
            "distinct_2_ratio": sum(r["distinct_2"]["distinct_ratio"] for r in rows) / len(rows),
            "repeated_trigram_fraction": sum(
                r["distinct_3"]["repeated_fraction"] for r in rows
            ) / len(rows),
            "mean_sentence_chars": sum(r["mean_sentence_chars"] for r in rows) / len(rows),
            "adjacent_sentence_cosine": sum(r["semantic"]["adjacent_sentence_cosine"] for r in rows) / len(rows),
            "adjacent_content_overlap": sum(r["semantic"]["adjacent_content_overlap"] for r in rows) / len(rows),
            "topic_drift_cosine": sum(r["semantic"]["topic_drift_cosine"] for r in rows) / len(rows),
            "prompt_keyword_retention": sum(r["semantic"]["prompt_keyword_retention"] for r in rows) / len(rows),
        }
    out = OUT / f"{args.model}{suffix}_seed{args.seed}.coherence.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "greedy_summary": result["greedy_summary"],
        "sampled_summary": result["sampled_temp07_topk20_summary"],
        "attention": result["attention"],
        "greedy_texts": [r["text"] for r in result["greedy"]],
    }, ensure_ascii=False, indent=2))
    tokenizer.close()


if __name__ == "__main__":
    main()
