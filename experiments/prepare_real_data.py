import hashlib
import json
import os
import random
import time
from pathlib import Path

os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parent / "data" / "hf-cache"))

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import torch
from datasets import load_dataset

from fourier_net.tokenizers.text import TextEncoder

ROOT = Path(__file__).resolve().parent / "data" / "real_data"
ROOT.mkdir(parents=True, exist_ok=True)
TEXTS_PATH = ROOT / "texts.json"
TOKENS_PATH = ROOT / "tokens.pt"
TOKENIZER_PATH = ROOT / "tokenizer.bundle"
STATS_PATH = ROOT / "stats.json"


def collect_texts():
    if TEXTS_PATH.exists():
        data = json.loads(TEXTS_PATH.read_text(encoding="utf-8"))
        print(f"cached texts: train={len(data['train'])} val={len(data['val'])}", flush=True)
        return data["train"], data["val"]

    print("streaming izumi-lab/wikipedia-ja-20230720 ...", flush=True)
    dataset = load_dataset(
        "izumi-lab/wikipedia-ja-20230720", split="train", streaming=True
    ).shuffle(seed=42, buffer_size=10_000)
    docs = []
    total_chars = 0
    started = time.perf_counter()
    for item in dataset:
        text = item.get("text")
        title = item.get("title")
        if not isinstance(text, str):
            continue
        text = text.strip()
        if len(text) < 500 or text == title:
            continue
        # Cap very long articles so the sample covers more topics.
        text = text[:6000]
        docs.append(text + "\n")
        total_chars += len(text) + 1
        if len(docs) % 100 == 0:
            print(f"docs={len(docs)} chars={total_chars:,} elapsed={time.perf_counter()-started:.1f}s", flush=True)
        if total_chars >= 2_600_000 and len(docs) >= 600:
            break

    rng = random.Random(123)
    rng.shuffle(docs)
    val_docs = []
    val_chars = 0
    while docs and val_chars < 250_000:
        doc = docs.pop()
        val_docs.append(doc)
        val_chars += len(doc)
    train_docs = []
    train_chars = 0
    for doc in docs:
        if train_chars >= 2_000_000:
            break
        train_docs.append(doc)
        train_chars += len(doc)

    TEXTS_PATH.write_text(
        json.dumps({"train": train_docs, "val": val_docs}, ensure_ascii=False),
        encoding="utf-8",
    )
    print(
        f"collected train_docs={len(train_docs)} train_chars={train_chars:,} "
        f"val_docs={len(val_docs)} val_chars={val_chars:,}",
        flush=True,
    )
    return train_docs, val_docs


def main():
    train_docs, val_docs = collect_texts()
    train_text = "\n".join(train_docs)
    val_text = "\n".join(val_docs)
    print(f"train_chars={len(train_text):,} val_chars={len(val_text):,}", flush=True)

    if TOKENS_PATH.exists() and TOKENIZER_PATH.exists() and STATS_PATH.exists():
        print(STATS_PATH.read_text(encoding="utf-8"))
        return

    tokenizer = TextEncoder(
        vocab_size=3072,
        cache_dir=ROOT / "tokenizer_cache",
        device="cpu",
    )
    started = time.perf_counter()
    try:
        for i in range(0, len(train_text), 1000):
            tokenizer.fit(train_text[i:i + 1000])
            if i and i % 200_000 == 0:
                print(
                    f"tokenizer fit {i:,}/{len(train_text):,} "
                    f"vocab={tokenizer.vocab_size} elapsed={time.perf_counter()-started:.1f}s",
                    flush=True,
                )
        print(
            f"tokenizer fitted vocab={tokenizer.vocab_size} "
            f"elapsed={time.perf_counter()-started:.1f}s",
            flush=True,
        )
        train_tokens = torch.tensor(tokenizer.encode(train_text), dtype=torch.long)
        val_tokens = torch.tensor(tokenizer.encode(val_text), dtype=torch.long)
        tokenizer.save(TOKENIZER_PATH)
    finally:
        tokenizer.close()

    torch.save({"train": train_tokens, "val": val_tokens}, TOKENS_PATH)
    stats = {
        "dataset": "izumi-lab/wikipedia-ja-20230720",
        "train_documents": len(train_docs),
        "val_documents": len(val_docs),
        "train_chars": len(train_text),
        "val_chars": len(val_text),
        "train_bytes": len(train_text.encode("utf-8")),
        "val_bytes": len(val_text.encode("utf-8")),
        "train_tokens": int(train_tokens.numel()),
        "val_tokens": int(val_tokens.numel()),
        "vocab_size": int(max(train_tokens.max().item(), val_tokens.max().item()) + 1),
        "train_chars_per_token": len(train_text) / int(train_tokens.numel()),
        "val_chars_per_token": len(val_text) / int(val_tokens.numel()),
        "train_text_sha256": hashlib.sha256(train_text.encode("utf-8")).hexdigest(),
        "val_text_sha256": hashlib.sha256(val_text.encode("utf-8")).hexdigest(),
    }
    STATS_PATH.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
