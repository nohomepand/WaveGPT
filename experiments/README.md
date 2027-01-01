# WaveGPT experiments (2026-12-31 – 2027-01-01 iteration)

Snapshot of the loss-reduction iteration: experiment scripts only.
Results, checkpoints, and tokenized data are not tracked
(`experiments/results/`, `experiments/data/` are gitignored);
regenerate them with the commands below.

## Current best results

Japanese Wikipedia, vocab 3,072 (1.14 chars/token), d128/L4, seq128,
batch16, seed 0. 

| run | val loss | BPB | tokens |
|---|---|---|---|
| attnwide, big data, 12,000 steps | **3.4669** | **1.5817** | 24.6M |
| baseline hybrid, small data, 3,000 steps | 3.9016 | 1.7800 | 6.1M |
| attnwide + Muon + WSD + EMA (1,000 steps) | 4.0928 | 1.8672 | 2.0M |
| nopos + attnwide + osc-lr×10 (1,000 steps) | 4.1902 | 1.9117 | 2.0M |
| eval7 (1,000 steps) | 4.6451 | 2.1192 | 2.0M |

Running at snapshot time (2027-01-01 08:36 JST, CPU): `bigbest2` =
nopos + attnwide + Muon + WSD + EMA0.999 + wd-split + osc-lr×10,
9,000 steps on big data.

What worked: data scale-up (biggest lever), Muon+WSD+EMA recipe,
removing absolute position embeddings, oscillator LR ×10–30,
Haar-wavelet embedding with **no** detail decay (decay 0.7 hurt),
attention sink + per-head distance bias (mainly coherence: less
repetition, less first-token attention).
What did not: more attention layers, more oscillator modes, deeper/
wider at fixed tokens, seq256 at fixed tokens, EMA alone at 1,000
steps, logit bias, LR 0.004.

## Run on CUDA

```bash
git clone https://github.com/nohomepand/WaveGPT.git
cd WaveGPT
uv sync            # Python 3.14 + torch 2.11.0+cu130 per pyproject.toml

# 1. Data: small set (2.0M chars, fits tokenizer vocab 3072),
#    then big set (+30M chars, same tokenizer, val unchanged).
uv run python experiments/prepare_real_data.py
uv run python experiments/prepare_big_data.py --target-chars 30000000

# 2. Quick 1,000-step comparison (best recipe). --device auto picks CUDA.
uv run python experiments/real_compare.py \
  --model eval8_wavelet_hybrid_decay10_attnwide --tag muonwsdema \
  --steps 1000 --batch 16 --seq 128 --lr 0.002 --seed 0 \
  --optimizer muon --schedule wsd --ema-decay 0.995 --wd-split \
  --device cuda

# 3. Current best long run (bigbest2 recipe). On CUDA, raise batch/steps
#    freely; keep tokens/step in mind when comparing losses.
uv run python experiments/real_compare.py \
  --model eval8_wavelet_hybrid_decay10_nopos_attnwide --tag bigbest2 \
  --data-dir experiments/data/real_data_big \
  --steps 9000 --batch 16 --seq 128 --lr 0.002 --seed 0 \
  --ema-decay 0.999 --optimizer muon --schedule wsd --wd-split \
  --osc-lr-mult 10 --device cuda

# 4. Long-form coherence / attention metrics for a finished run.
uv run python experiments/coherence_eval.py \
  --model eval8_wavelet_hybrid_decay10_nopos_attnwide --tag bigbest2 \
  --seed 0 --device cuda

# Interactive eval8 benchmark (dataset choice, training, chat):
uv run fourier-net
```

Notes:

- Checkpoints are written every 100 steps to `experiments/results/`
  (`*.ckpt.pt`) and a run resumes automatically if re-launched with
  identical arguments. Final weights: `*.pt`, metrics: `*.json`.
- `--device` accepts `auto` (default), `cuda`, `cpu`. The CPU numbers
  above used 4 threads; expect much higher tok/s on CUDA, so
  scale `--steps`/`--batch` up for the long run.
- Loss is tokenizer-dependent: compare `bits_per_byte` across
  tokenizer changes. At vocab 3,072, loss 2 ≈ 0.91 BPB.
- `real_compare.py --help` lists all variants (`--model` names are in
  `make_model`) and recipe flags (`--optimizer`, `--schedule`,
  `--ema-decay`, `--wd-split`, `--osc-lr-mult`, `--init-from`).

## Next experiments (prepared 2027-01-01)

```bash
# d256/L6 scaling variant (6.6M params), same recipe, 9,000 steps:
uv run python experiments/real_compare.py \
  --model eval8_wavelet_hybrid_decay10_nopos_attnwide_d256_l6 --tag d256l6 \
  --data-dir experiments/data/real_data_big \
  --steps 9000 --batch 16 --seq 128 --lr 0.002 --seed 0 \
  --ema-decay 0.999 --optimizer muon --schedule wsd --wd-split \
  --osc-lr-mult 10 --device cuda

# Sink-mass regularization (attention sink was 0.51-0.56 of mass):
# add --sink-reg 0.1 to the bigbest2 command above (try 0.03 / 0.1 / 0.3).
```
