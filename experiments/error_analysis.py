"""Error analysis for real_compare checkpoints (run only when training is idle).

Usage (from ~/workspace/wavegpt-smoke, PYTHONPATH set as in real_compare):
  python error_analysis.py --model eval8_d128_hybrid --seed 0
Reports validation NLL by target-token train-frequency bucket and by
position-in-window bucket, plus top-1 accuracy. Writes JSON next to the
checkpoint. Single-threaded by default to avoid competing with training.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path.home() / "workspace/wavegpt-smoke"))
from real_compare import make_model, ROOT, OUT  # noqa: E402

FREQ_BUCKETS = [(0, 0), (1, 4), (5, 19), (20, 99), (100, 499), (500, 10**9)]
POS_BUCKETS = [(0, 3), (4, 15), (16, 63), (64, 127)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--seq", type=int, default=128)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--threads", type=int, default=1)
    args = p.parse_args()
    torch.set_num_threads(args.threads)

    stats = json.loads((ROOT / "stats.json").read_text(encoding="utf-8"))
    tokens = torch.load(ROOT / "tokens.pt", weights_only=True)
    train, val = tokens["train"], tokens["val"]
    vocab = stats["vocab_size"]
    counts = torch.bincount(train, minlength=vocab)

    model = make_model(args.model, vocab)
    ckpt = torch.load(OUT / f"{args.model}_seed{args.seed}.pt", weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    def new_agg(buckets):
        return [{"lo": lo, "hi": hi, "nll": 0.0, "n": 0, "correct": 0}
                for lo, hi in buckets]

    freq_agg, pos_agg = new_agg(FREQ_BUCKETS), new_agg(POS_BUCKETS)
    total_nll, total_n, total_correct = 0.0, 0, 0
    starts = list(range(0, len(val) - args.seq, args.seq))
    with torch.no_grad():
        for i in range(0, len(starts), args.batch):
            chunk = starts[i:i + args.batch]
            x = torch.stack([val[j:j + args.seq] for j in chunk])
            y = torch.stack([val[j + 1:j + args.seq + 1] for j in chunk])
            logits = model(x)
            nll = F.cross_entropy(
                logits.reshape(-1, vocab), y.reshape(-1), reduction="none"
            ).reshape(y.shape)
            correct = logits.argmax(-1) == y
            total_nll += nll.sum().item()
            total_n += y.numel()
            total_correct += correct.sum().item()
            y_counts = counts[y]
            for agg, mask_src in ((freq_agg, y_counts),):
                for b in agg:
                    m = (mask_src >= b["lo"]) & (mask_src <= b["hi"])
                    b["nll"] += nll[m].sum().item()
                    b["n"] += int(m.sum())
                    b["correct"] += int(correct[m].sum())
            positions = torch.arange(args.seq).unsqueeze(0).expand_as(y)
            for b in pos_agg:
                m = (positions >= b["lo"]) & (positions <= b["hi"])
                b["nll"] += nll[m].sum().item()
                b["n"] += int(m.sum())
                b["correct"] += int(correct[m].sum())

    def finish(agg):
        for b in agg:
            b["mean_nll"] = b["nll"] / b["n"] if b["n"] else None
            b["accuracy"] = b["correct"] / b["n"] if b["n"] else None
            b["share_of_tokens"] = b["n"] / total_n
            b["share_of_nll"] = b["nll"] / total_nll
        return agg

    result = {
        "model": args.model, "seed": args.seed, "seq": args.seq,
        "val_loss": total_nll / total_n,
        "bits_per_byte": total_nll / stats["val_bytes"] / math.log(2),
        "top1_accuracy": total_correct / total_n,
        "by_target_train_frequency": finish(freq_agg),
        "by_position_in_window": finish(pos_agg),
    }
    out = OUT / f"{args.model}_seed{args.seed}.error_analysis.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
