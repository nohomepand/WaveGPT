"""Mix programming-language code into the WaveGPT training corpus.

Keeps the fixed Japanese Wikipedia validation set unchanged, so BPB and
coherence stay directly comparable. Code is tokenized with the existing
vocab-16384 tokenizer (no refit) and appended to the train tokens;
real_compare.py samples random windows, so the code share is set by
token count.

Sources, in order:
1. --code-dir (repeatable): local directories of source files.
2. Hugging Face bigcode/the-stack-smol, streamed per language.

Example (15% code):
  uv run python experiments/prepare_code_mix.py --code-ratio 0.15
"""
import argparse, hashlib, json, os, sys, time
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE.parent / "src"))
os.environ.setdefault("HF_HOME", str(BASE / "data" / "hf-cache"))

import torch
from fourier_net.tokenizers.text import TextEncoder

CODE_EXTS = {".py", ".js", ".ts", ".java", ".c", ".h", ".cpp", ".hpp",
             ".go", ".rs", ".rb", ".php", ".cs", ".swift", ".kt", ".scala",
             ".sh", ".lua", ".pl", ".r", ".jl", ".hs", ".ml", ".ex", ".erl"}
LANGUAGES = ["python", "java", "javascript", "go", "rust", "c", "cpp",
             "typescript", "ruby", "php"]


def collect_local(dirs, target_chars):
    docs, total = [], 0
    for d in dirs:
        for p in sorted(Path(d).rglob("*")):
            if total >= target_chars:
                return docs
            if p.suffix.lower() in CODE_EXTS and p.is_file():
                try:
                    text = p.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue
                if len(text) >= 200:
                    docs.append(text[:8000])
                    total += len(docs[-1])
    return docs


def collect_hf(target_chars):
    from datasets import load_dataset
    docs, total = [], 0
    per_lang = target_chars // len(LANGUAGES) + 1
    for lang in LANGUAGES:
        if total >= target_chars:
            break
        lang_total, started = 0, time.perf_counter()
        try:
            ds = load_dataset("bigcode/the-stack-smol", data_dir=lang,
                              split="train", streaming=True)
            for row in ds:
                text = row.get("content") or ""
                if len(text) < 200:
                    continue
                docs.append(text[:8000])
                lang_total += len(docs[-1]); total += len(docs[-1])
                if lang_total >= per_lang or total >= target_chars:
                    break
        except Exception as e:
            print(f"warning: {lang} failed: {e}", flush=True)
        print(f"{lang}: {lang_total:,} chars "
              f"({time.perf_counter()-started:.0f}s), total {total:,}",
              flush=True)
    return docs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code-ratio", type=float, default=0.15)
    ap.add_argument("--vocab", type=int, default=16384)
    ap.add_argument("--code-dir", action="append", default=[])
    args = ap.parse_args()
    assert 0 < args.code_ratio < 0.5

    src = BASE / f"data/real_data_big_v{args.vocab}"
    stats = json.loads((src / "stats.json").read_text(encoding="utf-8"))
    tokens = torch.load(src / "tokens.pt")
    wiki_tokens = int(tokens["train"].numel())
    # code tokens so code / (wiki + code) == ratio
    target_code_tokens = int(wiki_tokens * args.code_ratio
                             / (1 - args.code_ratio))
    # code tokenizes denser; ~2 chars/token is a safe planning figure,
    # we trim to the exact token count after encoding.
    target_chars = target_code_tokens * 2
    print(f"wiki train tokens {wiki_tokens:,}, target code tokens "
          f"{target_code_tokens:,} ({args.code_ratio:.0%})", flush=True)

    out = BASE / f"data/real_data_mix_v{args.vocab}_code{int(args.code_ratio*100)}"
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "code_texts.json"
    if cache.exists():
        docs = json.loads(cache.read_text(encoding="utf-8"))
        print(f"loaded {len(docs)} cached code docs", flush=True)
    else:
        docs = collect_local(args.code_dir, target_chars)
        if sum(len(d) for d in docs) < target_chars:
            docs += collect_hf(target_chars - sum(len(d) for d in docs))
        cache.write_text(json.dumps(docs, ensure_ascii=False),
                         encoding="utf-8")
    print(f"code docs {len(docs)}, chars {sum(len(d) for d in docs):,}",
          flush=True)

    encoder = TextEncoder.load(src / "tokenizer.bundle",
                               cache_dir=BASE / "data/tokenizer_cache")
    ids, started = [], time.perf_counter()
    for i, text in enumerate(docs):
        ids.extend(int(t) for t in encoder.encode(text))
        if len(ids) >= target_code_tokens:
            break
        if (i + 1) % 2000 == 0:
            print(f"\rencode {i+1}/{len(docs)} docs, {len(ids):,} tokens, "
                  f"{time.perf_counter()-started:.0f}s", end="", flush=True)
    print(flush=True)
    code_ids = torch.tensor(ids[:target_code_tokens], dtype=torch.long)
    train = torch.cat([tokens["train"], code_ids])
    torch.save({"train": train, "val": tokens["val"]}, out / "tokens.pt")
    # coherence_eval reads tokenizer.bundle + stats.json from data-dir
    (out / "tokenizer.bundle").write_bytes(
        (src / "tokenizer.bundle").read_bytes())
    new_stats = dict(stats)
    new_stats.update({
        "train_tokens": int(train.numel()),
        "code_tokens": int(code_ids.numel()),
        "code_ratio": int(code_ids.numel()) / int(train.numel()),
        "code_documents": len(docs),
    })
    (out / "stats.json").write_text(json.dumps(new_stats, indent=2),
                                    encoding="utf-8")
    encoder.close()
    print(json.dumps(new_stats, indent=2))


if __name__ == "__main__":
    main()
