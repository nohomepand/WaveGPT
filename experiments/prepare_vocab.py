"""Retokenize the big corpus with a larger vocabulary for BPB comparison.

Reads experiments/data/real_data/texts.json (train/val) and
experiments/data/real_data_big/texts_big.json (additional train docs),
fits a TextEncoder with --vocab, and writes a new data dir with the same
layout real_compare.py expects.  Validation texts are unchanged, so
bits-per-byte is directly comparable across vocab sizes.

Resumable: the fitted tokenizer bundle is saved as soon as fitting
finishes, and encoding progress is checkpointed every 1000 docs, so a
restart resumes instead of redoing the fit and encoding from scratch.
"""
import argparse, hashlib, json, sys, time
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE.parent / "src"))

import torch
from fourier_net.tokenizers.text import TextEncoder


def save_atomic(obj, path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vocab", type=int, default=8192)
    parser.add_argument("--fit-chars", type=int, default=20_000_000)
    args = parser.parse_args()

    small = json.loads((BASE / "data/real_data/texts.json").read_text(encoding="utf-8"))
    extra = json.loads((BASE / "data/real_data_big/texts_big.json").read_text(encoding="utf-8"))
    train_texts = small["train"] + extra
    val_texts = small["val"]

    out = BASE / f"data/real_data_big_v{args.vocab}"
    out.mkdir(parents=True, exist_ok=True)
    bundle = out / "tokenizer.bundle"

    if bundle.exists():
        encoder = TextEncoder.load(bundle, cache_dir=BASE / "data/tokenizer_cache")
        print(f"loaded fitted vocab={encoder.vocab_size} from {bundle}",
              flush=True)
    else:
        encoder = TextEncoder(vocab_size=args.vocab, device="cpu",
                              cache_dir=BASE / "data/tokenizer_cache")
        fitted = 0
        started = time.perf_counter()
        last_report = started
        for doc, text in enumerate(train_texts):
            if fitted >= args.fit_chars:
                break
            for i in range(0, len(text), 1000):
                encoder.fit(text[i:i + 1000])
            fitted += len(text)
            now = time.perf_counter()
            if now - last_report >= 5.0:
                last_report = now
                elapsed = now - started
                rate = fitted / elapsed if elapsed > 0 else 0
                eta = (args.fit_chars - fitted) / rate if rate > 0 else 0
                print(f"\rfit {fitted:,}/{args.fit_chars:,} chars "
                      f"({100 * fitted / args.fit_chars:.1f}%), "
                      f"doc {doc + 1}, vocab {encoder.vocab_size:,}, "
                      f"{rate:,.0f} chars/s, elapsed {elapsed:.0f}s, "
                      f"ETA {eta:.0f}s", end="", flush=True)
        print(flush=True)
        print(f"fitted vocab={encoder.vocab_size} on {fitted} chars "
              f"in {time.perf_counter() - started:.1f}s", flush=True)
        encoder.save(bundle)
        print(f"saved tokenizer bundle to {bundle}", flush=True)

    def tokenize(texts, label):
        partial = out / f"partial_{label}.pt"
        ids, start = [], 0
        if partial.exists():
            saved = torch.load(partial)
            ids, start = saved["ids"].tolist(), saved["next_doc"]
            print(f"{label} resuming at doc {start}/{len(texts)}, "
                  f"{len(ids)} tokens", flush=True)
        for i in range(start, len(texts)):
            ids.extend(int(t) for t in encoder.encode(texts[i]))
            if (i + 1) % 1000 == 0:
                save_atomic({"next_doc": i + 1,
                             "ids": torch.tensor(ids, dtype=torch.int32)},
                            partial)
            if (i + 1) % 5000 == 0:
                print(f"{label} {i + 1}/{len(texts)} docs, {len(ids)} tokens",
                      flush=True)
        partial.unlink(missing_ok=True)
        return torch.tensor(ids, dtype=torch.long)

    train_ids = tokenize(train_texts, "train")
    val_ids = tokenize(val_texts, "val")
    torch.save({"train": train_ids, "val": val_ids}, out / "tokens.pt")
    encoder.close()
    stats = {
        "train_documents": len(train_texts),
        "val_documents": len(val_texts),
        "train_chars": sum(len(t) for t in train_texts),
        "val_chars": sum(len(t) for t in val_texts),
        "val_bytes": sum(len(t.encode()) for t in val_texts),
        "train_tokens": int(train_ids.numel()),
        "val_tokens": int(val_ids.numel()),
        "vocab_size": encoder.vocab_size,
        "val_text_sha256": hashlib.sha256(
            "\n".join(val_texts).encode()).hexdigest(),
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
