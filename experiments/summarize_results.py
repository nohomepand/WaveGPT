#!/usr/bin/env python3
"""Aggregate real_compare result/coherence JSONs into a markdown table.

Lightweight, read-only. Run at deadline to build the final summary.
Usage: summarize_results.py [results_dir]
"""
import glob
import json
import os
import sys

RESULTS = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def load(path):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return None


def main():
    rows = []
    for path in sorted(glob.glob(os.path.join(RESULTS, "*.json"))):
        name = os.path.basename(path)
        if "coherence" in name or "error_analysis" in name:
            continue
        d = load(path)
        if not d:
            continue
        coh = load(path.replace(".json", ".coherence.json")) or {}
        g = coh.get("greedy_summary", {})
        s = coh.get("sampled_temp07_topk20_summary", {})
        attn_list = coh.get("attention") or []
        if isinstance(attn_list, dict):
            attn_list = [attn_list]
        def attn_mean(key):
            vals = [a[key] for a in attn_list
                    if isinstance(a, dict) and isinstance(a.get(key), (int, float))]
            return sum(vals) / len(vals) if vals else None
        attn = {"mean_distance": attn_mean("mean_attention_distance"),
                "mean_sink_mass": attn_mean("attention_sink_mass_mean")}
        rows.append({
            "name": name.replace("_seed0.json", ""),
            "loss": d.get("final_full_val_loss") or d.get("full_val_loss")
                    or d.get("val_loss"),
            "bpb": d.get("bits_per_byte"),
            "tok_s": d.get("train_tokens_per_second"),
            "params": d.get("params"),
            "tokens": d.get("tokens_seen"),
            "greedy_d2": g.get("distinct_2_ratio"),
            "greedy_rep3": g.get("repeated_trigram_fraction"),
            "sampled_d2": s.get("distinct_2_ratio"),
            "attn_dist": attn.get("mean_distance"),
            "sink": attn.get("mean_sink_mass"),
        })
    rows.sort(key=lambda r: (r["loss"] is None, r["loss"] or 0))

    def fmt(v, spec=".4f"):
        return format(v, spec) if isinstance(v, (int, float)) else "-"

    print("| run | val loss | BPB | tok/s | params | tokens | greedy d2 | "
          "greedy rep3 | sampled d2 | attn dist | sink |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print("| {name} | {loss} | {bpb} | {tok} | {params} | {tokens} | "
              "{gd2} | {grep} | {sd2} | {ad} | {sink} |".format(
                  name=r["name"], loss=fmt(r["loss"]), bpb=fmt(r["bpb"]),
                  tok=fmt(r["tok_s"], ".0f"),
                  params=fmt(r["params"], ",.0f"),
                  tokens=fmt(r["tokens"], ",.0f"),
                  gd2=fmt(r["greedy_d2"], ".3f"),
                  grep=fmt(r["greedy_rep3"], ".3f"),
                  sd2=fmt(r["sampled_d2"], ".3f"),
                  ad=fmt(r["attn_dist"], ".2f"),
                  sink=fmt(r["sink"], ".3f")))


if __name__ == "__main__":
    main()
