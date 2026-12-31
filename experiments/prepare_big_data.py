"""Collect additional Japanese Wikipedia train docs for WaveGPT scaling.

Prepared 2026-12-31 20:10 JST check while cycle3 training was running;
do NOT run concurrently with training (tokenization competes for CPU).

Design:
- Same source/filter/cap as wavegpt-smoke/prepare_real_data.py
  (izumi-lab/wikipedia-ja-20230720, len>=500, cap 6000 chars/doc).
- Excludes every existing train AND val doc by exact SHA-256 of the
  stored text (doc + "\\n"), so the fixed validation set stays clean
  regardless of streaming order.
- Dedups within the new collection by the same hash.
- Checkpoints collected texts to texts_big.json every 500 docs and
  resumes from it, so a restart does not lose streaming progress.
- Tokenizes with the EXISTING vocab-3072 tokenizer bundle (no refit),
  keeping loss/BPB directly comparable with the baseline.
- Output dir wavegpt-smoke/real_data_big/ with tokens.pt
  {train: original train + new train, val: unchanged val} and
  stats.json in the same schema as real_data/stats.json.
  Next step after cycle3: add a --data-dir argument to
  real_compare.py (do not edit it while the cycle3 queue is invoking
  it) and point it at real_data_big for the long run.
"""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

os.environ.setdefault(
    "HF_HOME", str(Path(__file__).resolve().parent / "data" / "hf-cache")
)

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import torch
from datasets import load_dataset

from fourier_net.tokenizers.text import TextEncoder

SMOKE = Path(__file__).resolve().parent / "data"
OLD = SMOKE / "real_data"
OUT = SMOKE / "real_data_big"
TEXTS_BIG = OUT / "texts_big.json"


def doc_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def collect(target_chars: int) -> list[str]:
    OUT.mkdir(parents=True, exist_ok=True)
    old = json.loads((OLD / "texts.json").read_text(encoding="utf-8"))
    excluded = {doc_hash(d) for d in old["train"] + old["val"]}
    docs: list[str] = []
    if TEXTS_BIG.exists():
        docs = json.loads(TEXTS_BIG.read_text(encoding="utf-8"))
        excluded |= {doc_hash(d) for d in docs}
        print(f"resuming: {len(docs)} docs already collected", flush=True)
    total_chars = sum(len(d) for d in docs)
    if total_chars >= target_chars:
        return docs

    dataset = load_dataset(
        "izumi-lab/wikipedia-ja-20230720", split="train", streaming=True
    ).shuffle(seed=42, buffer_size=10_000)
    started = time.perf_counter()
    seen = 0
    for item in dataset:
        text = item.get("text")
        title = item.get("title")
        if not isinstance(text, str):
            continue
        text = text.strip()
        if len(text) < 500 or text == title:
            continue
        doc = text[:6000] + "\n"
        seen += 1
        h = doc_hash(doc)
        if h in excluded:
            continue
        excluded.add(h)
        docs.append(doc)
        total_chars += len(doc)
        if len(docs) % 500 == 0:
            TEXTS_BIG.write_text(
                json.dumps(docs, ensure_ascii=False), encoding="utf-8"
            )
            print(
                f"docs={len(docs)} chars={total_chars:,} seen={seen} "
                f"elapsed={time.perf_counter() - started:.1f}s",
                flush=True,
            )
        if total_chars >= target_chars:
            break
    TEXTS_BIG.write_text(json.dumps(docs, ensure_ascii=False), encoding="utf-8")
    print(f"collected new docs={len(docs)} chars={total_chars:,}", flush=True)
    return docs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-chars", type=int, default=30_000_000)
    args = parser.parse_args()

    new_docs = collect(args.target_chars)
    old = json.loads((OLD / "texts.json").read_text(encoding="utf-8"))
    old_stats = json.loads((OLD / "stats.json").read_text(encoding="utf-8"))
    old_tokens = torch.load(OLD / "tokens.pt", weights_only=True)

    tokenizer = TextEncoder.load(
        OLD / "tokenizer.bundle", cache_dir=OUT / "tokenizer_cache"
    )
    started = time.perf_counter()
    chunks: list[torch.Tensor] = []
    total_new_tokens = 0
    try:
        for i, doc in enumerate(new_docs):
            ids = torch.tensor(tokenizer.encode(doc), dtype=torch.long)
            chunks.append(ids)
            total_new_tokens += int(ids.numel())
            if i and i % 2000 == 0:
                print(
                    f"tokenized {i}/{len(new_docs)} docs, "
                    f"{total_new_tokens:,} tokens, "
                    f"elapsed={time.perf_counter() - started:.1f}s",
                    flush=True,
                )
    finally:
        tokenizer.close()

    new_train = torch.cat(chunks) if chunks else torch.empty(0, dtype=torch.long)
    train_tokens = torch.cat([old_tokens["train"], new_train])
    val_tokens = old_tokens["val"]
    torch.save({"train": train_tokens, "val": val_tokens}, OUT / "tokens.pt")

    train_chars = old_stats["train_chars"] + sum(len(d) for d in new_docs)
    stats = {
        "dataset": "izumi-lab/wikipedia-ja-20230720",
        "train_documents": old_stats["train_documents"] + len(new_docs),
        "val_documents": old_stats["val_documents"],
        "train_chars": train_chars,
        "val_chars": old_stats["val_chars"],
        "train_bytes": None,  # not recomputed; val_bytes is what BPB needs
        "val_bytes": old_stats["val_bytes"],
        "train_tokens": int(train_tokens.numel()),
        "val_tokens": int(val_tokens.numel()),
        "vocab_size": old_stats["vocab_size"],
        "train_chars_per_token": train_chars / int(train_tokens.numel()),
        "val_chars_per_token": old_stats["val_chars_per_token"],
        "val_text_sha256": old_stats["val_text_sha256"],
        "note": "train = original train + hash-excluded additional docs; "
        "val identical to real_data; same vocab-3072 tokenizer",
    }
    (OUT / "stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
