import argparse
import copy
import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from fourier_net import eval7, eval8

import sys
BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE.parent / "src"))
from wavelet_embedding import WaveletSpectralLM
from fourier_net.tokenizers.text import TextEncoder

ROOT = BASE / "data" / "real_data"
OUT = BASE / "results"
OUT.mkdir(parents=True, exist_ok=True)


class TinyTransformerTied(nn.Module):
    def __init__(self, vocab, d=128, layers=4, max_len=512):
        super().__init__()
        self.vocab_size = vocab
        self.max_len = max_len
        self.embed = nn.Embedding(vocab, d)
        nn.init.normal_(self.embed.weight, std=0.02)
        self.pos = nn.Parameter(torch.randn(max_len, d) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=4,
            dim_feedforward=256,
            dropout=0.0,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers)
        self.norm = eval8.RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.embed.weight

    def forward(self, idx):
        seq = idx.shape[1]
        mask = torch.triu(
            torch.full((seq, seq), float("-inf"), device=idx.device), diagonal=1
        )
        x = self.embed(idx) + self.pos[:seq].unsqueeze(0)
        x = self.encoder(x, mask=mask)
        return self.head(self.norm(x))


class LogitBiasWrapper(nn.Module):
    """Adds a learnable per-token logit bias (frequency prior) to a base LM.

    Hypothesis (internal viz): tied head + rare-token large norms; a bias
    lets unigram frequency be modeled without distorting embeddings.
    Delegates recurrent API so coherence_eval / eval8.complete work.
    """
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.vocab_size = base.vocab_size
        self.logit_bias = nn.Parameter(torch.zeros(base.vocab_size))
    def forward(self, idx):
        return self.base(idx) + self.logit_bias
    def init_states(self, batch_size, device):
        return self.base.init_states(batch_size, device)
    def step_recurrent(self, token_ids, position, states):
        logits, new_states = self.base.step_recurrent(token_ids, position, states)
        return logits + self.logit_bias, new_states
    @property
    def blocks(self):
        return self.base.blocks
    @property
    def embed(self):
        return self.base.embed
    @property
    def pos_embed(self):
        return self.base.pos_embed
    @property
    def max_len(self):
        return self.base.max_len


class HybridMuonAdam(torch.optim.Optimizer):
    """Muon for 2-D matrices, AdamW for everything else (torch's Muon
    rejects non-2-D params, so a hybrid needs this wrapper).  Scheduler
    sees the combined param_groups; LRs are synced to sub-optimizers."""
    def __init__(self, groups):
        defaults={"lr":0.002,"weight_decay":0.0}
        super().__init__(groups, defaults)
        self._subs=[]
        for group in self.param_groups:
            if group.get("use_muon"):
                sub=torch.optim.Muon([{"params":group["params"],"lr":group["lr"],
                                       "weight_decay":group["weight_decay"]}])
            else:
                sub=torch.optim.AdamW([{"params":group["params"],"lr":group["lr"],
                                        "weight_decay":group["weight_decay"],
                                        "betas":group.get("betas",(0.9,0.95))}])
            self._subs.append(sub)
    @torch.no_grad()
    def step(self, closure=None):
        loss=closure() if closure is not None else None
        for group,sub in zip(self.param_groups,self._subs):
            sub.param_groups[0]["lr"]=group["lr"]
            sub.step()
        return loss
    def state_dict(self):
        return {"subs":[sub.state_dict() for sub in self._subs],
                "lrs":[g["lr"] for g in self.param_groups]}
    def load_state_dict(self,state):
        for sub,sd in zip(self._subs,state["subs"]):
            sub.load_state_dict(sd)
        for group,lr in zip(self.param_groups,state.get("lrs",[])):
            group["lr"]=lr


class WideAttention(nn.Module):
    """Attention variant: optional multi-scale distance bias, learned sink,
    and QK normalization.

    Slopes differ by head so some heads stay local while others can use the
    whole window.  The sink is a zero-value denominator term: a head can
    choose "attend nowhere" instead of dumping probability on token 0.
    QK norm prevents a few large logits from making attention collapse to
    the nearest token / first token early in training.
    """
    def __init__(self, base, *, multiscale=False, sink=False, qk_norm=False):
        super().__init__()
        self.dim=base.dim; self.num_heads=base.num_heads
        self.head_dim=base.head_dim; self.window=base.window
        self.qkv=base.qkv; self.out=base.out
        self.multiscale=multiscale; self.sink=sink; self.qk_norm=qk_norm
        slopes=torch.tensor([0.5,0.125,0.03125,0.0078125])
        if self.num_heads != 4:
            slopes=torch.logspace(-0.3,-2.1,self.num_heads)
        self.register_buffer("slopes", slopes)
        self.sink_logit=nn.Parameter(torch.zeros(self.num_heads)) if sink else None
        self.q_norm=eval8.RMSNorm(self.head_dim) if qk_norm else None
        self.k_norm=eval8.RMSNorm(self.head_dim) if qk_norm else None
    def _split(self,h):
        batch,seq,_=h.shape
        qkv=self.qkv(h).view(batch,seq,3,self.num_heads,self.head_dim)
        q,k,v=qkv.unbind(dim=2)
        return q.transpose(1,2),k.transpose(1,2),v.transpose(1,2)
    def _attend(self,q,k,v,dist):
        if self.q_norm is not None:
            q=self.q_norm(q); k=self.k_norm(k)
        scores=torch.matmul(q,k.transpose(-2,-1))/math.sqrt(self.head_dim)
        if self.multiscale:
            scores=scores-self.slopes.view(1,-1,1,1)*dist.to(scores.dtype)
        mask=(dist<0)|(dist>=self.window)
        scores=scores.masked_fill(mask,float("-inf"))
        if self.sink:
            # Softmax with an extra zero-value sink logit per head.
            sink=self.sink_logit.view(1,-1,1,1).expand(scores.shape[0],-1,scores.shape[2],1)
            full=torch.softmax(torch.cat([scores,sink],dim=-1),dim=-1)
            self.last_sink_mass=full[...,-1].mean()
            attn=full[...,:-1]
        else:
            attn=torch.softmax(scores,dim=-1)
        return torch.matmul(attn,v)
    def forward(self,h):
        batch,seq,_=h.shape
        q,k,v=self._split(h)
        pos=torch.arange(seq,device=h.device)
        q=eval8._apply_rope(q,pos); k=eval8._apply_rope(k,pos)
        dist=pos.unsqueeze(1)-pos.unsqueeze(0)
        y=self._attend(q,k,v,dist).transpose(1,2).reshape(batch,seq,self.dim)
        return self.out(y)
    def step(self,h_t,position,cache):
        batch=h_t.shape[0]
        qkv=self.qkv(h_t).view(batch,3,self.num_heads,self.head_dim)
        q,k,v=qkv.unbind(dim=1)
        q=q.unsqueeze(2); k=k.unsqueeze(2); v=v.unsqueeze(2)
        pos=torch.tensor([position],device=h_t.device)
        q=eval8._apply_rope(q,pos); k=eval8._apply_rope(k,pos)
        if cache is None:
            k_all,v_all=k,v
        else:
            k_all=torch.cat([cache[0],k],dim=2); v_all=torch.cat([cache[1],v],dim=2)
        k_all=k_all[:,:,-self.window:]; v_all=v_all[:,:,-self.window:]
        start=position-k_all.shape[2]+1
        dist=torch.arange(position,start-1,-1,device=h_t.device).view(1,1,1,-1)
        y=self._attend(q,k_all,v_all,dist).reshape(batch,self.dim)
        return self.out(y),(k_all,v_all)

def _replace_attention(model,**kwargs):
    for block in model.blocks:
        if getattr(block,"attention",None) is not None:
            block.attention=WideAttention(block.attention,**kwargs)
    return model


def _wavelet_decay10(vocab):
    return WaveletSpectralLM(
        vocab, embed_dim=128, num_layers=4, max_len=512,
        attention_every=4, detail_decay=1.0,
    )


def make_model(name, vocab):
    if name == "eval7_d128":
        return eval7.SpectralCompressedLM(
            vocab, embed_dim=128, compression_ratio=1.0,
            num_layers=4, max_len=128,
        )
    if name == "eval8_d128_no_attention":
        return eval8.SpectralLMV2(
            vocab, embed_dim=128, num_layers=4, max_len=512,
            attention_every=0,
        )
    if name == "eval8_d128_hybrid":
        return eval8.SpectralLMV2(
            vocab, embed_dim=128, num_layers=4, max_len=512,
            attention_every=4,
        )
    if name == "transformer_d128":
        return TinyTransformerTied(vocab, d=128, layers=4, max_len=512)
    if name == "eval8_wavelet_hybrid":
        return WaveletSpectralLM(
            vocab, embed_dim=128, num_layers=4, max_len=512,
            attention_every=4, detail_decay=0.7,
        )
    if name == "eval8_wavelet_hybrid_decay04":
        return WaveletSpectralLM(
            vocab, embed_dim=128, num_layers=4, max_len=512,
            attention_every=4, detail_decay=0.4,
        )
    if name == "eval8_wavelet_hybrid_decay10":
        return WaveletSpectralLM(
            vocab, embed_dim=128, num_layers=4, max_len=512,
            attention_every=4, detail_decay=1.0,
        )
    if name == "eval8_wavelet_hybrid_coeff64":
        return WaveletSpectralLM(
            vocab, embed_dim=128, num_layers=4, max_len=512,
            attention_every=4, detail_decay=0.7, active_coeffs=64,
        )
    if name == "eval8_wavelet_hybrid_reg":
        model = WaveletSpectralLM(
            vocab, embed_dim=128, num_layers=4, max_len=512,
            attention_every=4, detail_decay=0.7,
        )
        model.detail_reg_strength = 0.5
        return model
    if name == "eval8_d256_l6_hybrid":
        return eval8.SpectralLMV2(
            vocab, embed_dim=256, num_layers=6, max_len=512,
            attention_every=3, num_heads=8,
        )
    if name == "eval8_d192_l6_hybrid":
        return eval8.SpectralLMV2(
            vocab, embed_dim=192, num_layers=6, max_len=512,
            attention_every=3, num_heads=6,
        )
    if name == "eval8_d128_hybrid_attn2":
        return eval8.SpectralLMV2(
            vocab, embed_dim=128, num_layers=4, max_len=512,
            attention_every=2,
        )
    if name == "eval8_d128_hybrid_modes8":
        return eval8.SpectralLMV2(
            vocab, embed_dim=128, num_layers=4, max_len=512,
            attention_every=4, modes=8,
        )
    if name == "eval8_d128_l6_hybrid":
        return eval8.SpectralLMV2(
            vocab, embed_dim=128, num_layers=6, max_len=512,
            attention_every=3,
        )
    if name == "eval8_wavelet_hybrid_decay10_nopos":
        model = _wavelet_decay10(vocab)
        with torch.no_grad():
            model.pos_embed.zero_()
        model.pos_embed.requires_grad_(False)
        return model
    if name == "eval8_wavelet_hybrid_decay10_logitbias":
        return LogitBiasWrapper(_wavelet_decay10(vocab))
    if name == "eval8_wavelet_hybrid_decay10_attnsink":
        return _replace_attention(_wavelet_decay10(vocab), sink=True, qk_norm=True)
    if name == "eval8_wavelet_hybrid_decay10_attnwide":
        return _replace_attention(_wavelet_decay10(vocab), multiscale=True, sink=True, qk_norm=True)
    if name == "eval8_wavelet_hybrid_decay10_nopos_attnwide":
        model = _replace_attention(_wavelet_decay10(vocab), multiscale=True, sink=True, qk_norm=True)
        with torch.no_grad():
            model.pos_embed.zero_()
        model.pos_embed.requires_grad_(False)
        return model
    if name == "eval8_wavelet_hybrid_decay10_nopos_attnwide_d256_l6":
        # Best-recipe scaling variant for CUDA: Haar basis needs power-of-2
        # width, so d256 (not d192). Attention in 2 of 6 layers.
        model = WaveletSpectralLM(
            vocab, embed_dim=256, num_layers=6, max_len=512,
            attention_every=3, num_heads=8, detail_decay=1.0,
        )
        model = _replace_attention(model, multiscale=True, sink=True, qk_norm=True)
        with torch.no_grad():
            model.pos_embed.zero_()
        model.pos_embed.requires_grad_(False)
        return model
    if name == "eval8_dct_hybrid_decay10_nopos_attnwide_d256_l6":
        # Same architecture as the Wavelet best recipe, DCT embedding basis.
        model = WaveletSpectralLM(
            vocab, embed_dim=256, num_layers=6, max_len=512,
            attention_every=3, num_heads=8, detail_decay=1.0, basis="dct",
        )
        model = _replace_attention(model, multiscale=True, sink=True, qk_norm=True)
        with torch.no_grad():
            model.pos_embed.zero_()
        model.pos_embed.requires_grad_(False)
        return model
    if name == "eval8_dct_hybrid_decay10_nopos_attnwide":
        model = WaveletSpectralLM(
            vocab, embed_dim=128, num_layers=4, max_len=512,
            attention_every=4, num_heads=4, detail_decay=1.0, basis="dct",
        )
        model = _replace_attention(model, multiscale=True, sink=True, qk_norm=True)
        with torch.no_grad():
            model.pos_embed.zero_()
        model.pos_embed.requires_grad_(False)
        return model
    if name in ("eval8_wavelet_hybrid_decay10_nopos_attnwide_d512_l8",
                "eval8_wavelet_hybrid_decay10_nopos_attnwide_d256_l8"):
        dim, layers, heads = (512, 8, 8) if "d512" in name else (256, 8, 8)
        model = WaveletSpectralLM(
            vocab, embed_dim=dim, num_layers=layers, max_len=512,
            attention_every=2, num_heads=heads, detail_decay=1.0,
        )
        model = _replace_attention(model, multiscale=True, sink=True, qk_norm=True)
        with torch.no_grad():
            model.pos_embed.zero_()
        model.pos_embed.requires_grad_(False)
        return model
    if name == "eval8_d128_hybrid_untied":
        return eval8.SpectralLMV2(
            vocab, embed_dim=128, num_layers=4, max_len=512,
            attention_every=4, tie_embeddings=False,
        )
    raise ValueError(name)


@torch.no_grad()
def sampled_val_loss(model, data, seq, batch):
    model.eval()
    starts = torch.linspace(0, len(data) - seq - 2, 32).long()
    losses = []
    for i in range(0, len(starts), batch):
        chunk = starts[i:i + batch]
        dev = next(model.parameters()).device
        x = torch.stack([data[j:j + seq] for j in chunk]).to(dev)
        y = torch.stack([data[j + 1:j + seq + 1] for j in chunk]).to(dev)
        logits = model(x)
        losses.append(F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), y.reshape(-1)
        ).item())
    model.train()
    return sum(losses) / len(losses)


@torch.no_grad()
def full_val_loss(model, data, seq, batch):
    model.eval()
    total_nll = 0.0
    total_tokens = 0
    starts = list(range(0, len(data) - seq, seq))
    for i in range(0, len(starts), batch):
        chunk = starts[i:i + batch]
        dev = next(model.parameters()).device
        x = torch.stack([data[j:j + seq] for j in chunk]).to(dev)
        y = torch.stack([data[j + 1:j + seq + 1] for j in chunk]).to(dev)
        logits = model(x)
        total_nll += F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            y.reshape(-1),
            reduction="sum",
        ).item()
        total_tokens += y.numel()
    model.train()
    return total_nll / total_tokens, total_tokens


def generate_transformer(model, tokenizer, prompt, max_new=80):
    ids = [int(i) for i in tokenizer.encode(prompt)]
    decoder = tokenizer.getDecoder()
    generated = []
    model.eval()
    with torch.no_grad():
        for _ in range(max_new):
            x = torch.tensor([ids[-128:]], dtype=torch.long)
            logits = model(x)[0, -1] / 0.8
            top_values, _ = torch.topk(logits, 8)
            logits = logits.clone()
            logits[logits < top_values[-1]] = float("-inf")
            next_id = int(torch.multinomial(F.softmax(logits, dim=-1), 1))
            ids.append(next_id)
            generated.append(next_id)
            text = decoder.decode(generated)
            if "\n" in text:
                return text.split("\n", 1)[0].strip()
    return decoder.decode(generated).strip()


def freq_precondition_grads(model, strength):
    """Heat-equation-style gradient preconditioning.

    Diffusion spreads low frequencies slowly in parameter space too:
    coarse (low-frequency) directions of a weight matrix move sluggishly
    under plain gradient descent.  In the DCT basis along the input dim
    we amplify low-frequency gradient components by
    1 + strength * exp(-f / (D/8)), i.e. an approximate inverse of the
    diffusion operator (I - alpha * Laplacian)^-1 restricted to a
    low-frequency boost.  Applied to 2-D weights only.
    """
    if not strength:
        return
    with torch.no_grad():
        for param in model.parameters():
            if param.grad is None or param.ndim != 2 or param.shape[1] < 8:
                continue
            g = param.grad
            d = g.shape[1]
            # DCT-II via FFT-free matrix for small dims (cached on device)
            key = (d, g.device)
            basis = _DCT_CACHE.get(key)
            if basis is None:
                n = torch.arange(d, device=g.device, dtype=torch.float32)
                basis = torch.cos(math.pi * (n.unsqueeze(0) + 0.5) * n.unsqueeze(1) / d)
                basis = basis * math.sqrt(2.0 / d)
                basis[0] *= 1.0 / math.sqrt(2.0)
                _DCT_CACHE[key] = basis
            gain = _GAIN_CACHE.get((d, g.device, strength))
            if gain is None:
                freqs = torch.arange(d, device=g.device, dtype=torch.float32)
                gain = 1.0 + strength * torch.exp(-freqs / (d / 8.0))
                _GAIN_CACHE[(d, g.device, strength)] = gain
            coeff = g.float() @ basis.T
            param.grad = ((coeff * gain) @ basis).to(g.dtype)


_DCT_CACHE = {}
_GAIN_CACHE = {}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seq", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="auto", help="auto|cuda|cpu")
    parser.add_argument("--tag", default="")
    parser.add_argument("--data-dir", default=str(ROOT))
    parser.add_argument("--freq-precond", type=float, default=0.0,
                        help="boost low-frequency gradient components along "
                             "the input dim of 2-D weights (DCT preconditioner)")
    parser.add_argument("--sink-reg", type=float, default=0.0,
                        help="penalty coefficient on mean attention sink mass")
    parser.add_argument("--osc-lr-mult", type=float, default=1.0,
                        help="LR multiplier for log_tau/omega; also removes "
                             "weight decay from oscillator params when != 1")
    parser.add_argument("--optimizer", choices=("adamw","muon"), default="adamw")
    parser.add_argument("--schedule", choices=("onecycle","wsd"), default="onecycle")
    parser.add_argument("--ema-decay", type=float, default=0.0)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--wd-split", action="store_true", help="no WD on 1-D/embed/osc params")
    parser.add_argument("--init-from", default="",
                        help="warm-start weights from a .pt state_dict or "
                             "checkpoint (fresh optimizer/schedule); for "
                             "continuing a finished long run")
    args = parser.parse_args()

    device = torch.device(
        "cuda" if (args.device == "auto" and torch.cuda.is_available())
        else args.device if args.device != "auto" else "cpu")
    print(json.dumps({"device": str(device),
                      "cuda_device": torch.cuda.get_device_name(0) if device.type == "cuda" else None}), flush=True)
    if device.type == "cpu":
        torch.set_num_threads(args.threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    data_dir = Path(args.data_dir).expanduser()
    stats = json.loads((data_dir / "stats.json").read_text(encoding="utf-8"))
    tokens = torch.load(data_dir / "tokens.pt", weights_only=True)
    train_data = tokens["train"]
    val_data = tokens["val"]
    vocab = stats["vocab_size"]

    torch.manual_seed(args.seed)
    model = make_model(args.model, vocab).to(device)
    if args.init_from:
        init_path = Path(args.init_from).expanduser()
        payload = torch.load(init_path, weights_only=False, map_location="cpu")
        state = payload.get("state_dict", payload) if isinstance(payload, dict) else payload
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(json.dumps({"init_from": str(init_path),
                          "missing": list(missing),
                          "unexpected": list(unexpected)}), flush=True)
        if missing or unexpected:
            raise RuntimeError(f"init-from key mismatch: {missing} / {unexpected}")
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    # Parameter groups: no weight decay on 1-D params (norms/biases/sink),
    # oscillator time constants, or embeddings.  This is the standard
    # split; decaying norms/oscillators toward zero is not regularization
    # toward a sensible prior.
    def _no_decay(pname, param):
        return (param.ndim < 2 or pname.endswith((".log_tau", ".omega"))
                or "embed" in pname or pname.endswith("pos_embed"))
    if args.optimizer == "muon":
        muon_params, adam_decay, adam_nodecay, osc_params = [], [], [], []
        for pname, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if pname.endswith((".log_tau", ".omega")):
                osc_params.append(param)
            elif param.ndim == 2 and not _no_decay(pname, param):  # Muon rejects 3-D (e.g. spectral kernels [128,1,4]); those go to AdamW decay group
                muon_params.append(param)
            elif _no_decay(pname, param):
                adam_nodecay.append(param)
            else:
                adam_decay.append(param)
        print(json.dumps({"muon_params": len(muon_params),
                          "adam_params": len(adam_decay)+len(adam_nodecay),
                          "osc_params": len(osc_params),
                          "osc_lr_mult": args.osc_lr_mult}), flush=True)
        optimizer = HybridMuonAdam(
            [
                {"params": muon_params, "lr": 0.02, "weight_decay": args.weight_decay,
                 "use_muon": True},
                {"params": adam_decay, "lr": args.lr, "weight_decay": args.weight_decay,
                 "use_muon": False, "betas": (0.9, 0.95)},
                {"params": adam_nodecay, "lr": args.lr, "weight_decay": 0.0,
                 "use_muon": False, "betas": (0.9, 0.95)},
                {"params": osc_params, "lr": args.lr * args.osc_lr_mult,
                 "weight_decay": 0.0, "use_muon": False, "betas": (0.9, 0.95)},
            ]
        )
        max_lrs = [0.02, args.lr, args.lr, args.lr * args.osc_lr_mult]
    elif args.osc_lr_mult != 1.0:
        osc, rest = [], []
        for pname, param in model.named_parameters():
            if not param.requires_grad:
                continue
            (osc if pname.endswith((".log_tau", ".omega")) else rest).append(param)
        print(json.dumps({"osc_params": len(osc), "osc_lr_mult": args.osc_lr_mult}),
              flush=True)
        if args.wd_split:
            rest_ids = {id(p) for p in rest}
            decay = [p for n, p in model.named_parameters()
                     if p.requires_grad and id(p) in rest_ids
                     and not _no_decay(n, p)]
            decay_ids = {id(p) for p in decay}
            nodecay = [p for p in rest if id(p) not in decay_ids]
            groups = [
                {"params": decay, "lr": args.lr, "weight_decay": args.weight_decay},
                {"params": nodecay, "lr": args.lr, "weight_decay": 0.0},
                {"params": osc, "lr": args.lr * args.osc_lr_mult,
                 "weight_decay": 0.0},
            ]
            max_lrs = [args.lr, args.lr, args.lr * args.osc_lr_mult]
        else:
            groups = [
                {"params": rest, "lr": args.lr, "weight_decay": args.weight_decay},
                {"params": osc, "lr": args.lr * args.osc_lr_mult,
                 "weight_decay": 0.0},
            ]
            max_lrs = [args.lr, args.lr * args.osc_lr_mult]
        optimizer = torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, 0.95))
    elif not args.wd_split:
        # Original baseline grouping, kept for exact comparability.
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=args.lr, weight_decay=args.weight_decay,
            betas=(0.9, 0.95))
        max_lrs = [args.lr]
    else:
        decay, nodecay = [], []
        for pname, param in model.named_parameters():
            if not param.requires_grad:
                continue
            (nodecay if _no_decay(pname, param) else decay).append(param)
        optimizer = torch.optim.AdamW(
            [
                {"params": decay, "lr": args.lr, "weight_decay": args.weight_decay},
                {"params": nodecay, "lr": args.lr, "weight_decay": 0.0},
            ], lr=args.lr, betas=(0.9, 0.95),
        )
        max_lrs = [args.lr, args.lr]
    if args.schedule == "wsd":
        warmup = max(1, int(0.05 * args.steps))
        decay_start = int(0.75 * args.steps)
        def _wsd(step):
            if step < warmup:
                return (step + 1) / warmup
            if step < decay_start:
                return 1.0
            t = (step - decay_start) / max(1, args.steps - decay_start)
            return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * t))
        # LambdaLR multiplies each group's initial lr; set initial=max first.
        for group, peak in zip(optimizer.param_groups, max_lrs):
            group["lr"] = peak
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _wsd)
    else:
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=max_lrs, total_steps=args.steps, pct_start=0.05,
            cycle_momentum=(args.optimizer != "muon"),
        )
    ema_state = None
    best_sampled_val = float('inf')
    best_state = None
    best_step = None
    if args.ema_decay > 0:
        ema_state = {k: v.detach().clone().float()
                     for k, v in model.state_dict().items()}

    # Identical batch order for every model.
    generator = torch.Generator().manual_seed(100 + args.seed)
    all_starts = torch.randint(
        len(train_data) - args.seq - 1,
        (args.steps, args.batch),
        generator=generator,
    )

    run_name = f"{args.model}{('_' + args.tag) if args.tag else ''}_seed{args.seed}"
    checkpoint_path = OUT / f"{run_name}.ckpt.pt"
    history = []
    start_step = 0
    elapsed_offset = 0.0
    if checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, weights_only=False, map_location="cpu")
        expected = {
            "model": args.model,
            "steps": args.steps,
            "batch": args.batch,
            "seq": args.seq,
            "lr": args.lr,
            "seed": args.seed,
            "data_dir": str(data_dir),
            "osc_lr_mult": args.osc_lr_mult,
            "sink_reg": args.sink_reg,
            "freq_precond": args.freq_precond,
            "optimizer": args.optimizer,
            "schedule": args.schedule,
            "ema_decay": args.ema_decay,
            "weight_decay": args.weight_decay,
            "wd_split": args.wd_split,
            "init_from": args.init_from,
        }
        saved = checkpoint.get("args", {})
        # Old checkpoints lack data_dir/osc_lr_mult; they used defaults.
        saved = {"data_dir": str(ROOT), "osc_lr_mult": 1.0, "sink_reg": 0.0, "freq_precond": 0.0, "optimizer": "adamw", "schedule": "onecycle", "ema_decay": 0.0, "weight_decay": 0.01, "wd_split": False, "init_from": "", **saved}
        # init_from only matters at step 0; old checkpoints may lack it.
        saved.pop("init_from", None); expected.pop("init_from", None)
        if saved != expected:
            raise RuntimeError(
                f"Checkpoint args mismatch: {checkpoint_path} {saved} != {expected}")
        model.load_state_dict(checkpoint["state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        if ema_state is not None and checkpoint.get("ema_state") is not None:
            ema_state = checkpoint["ema_state"]
        best_sampled_val = checkpoint.get("best_sampled_val", float("inf"))
        best_state = checkpoint.get("best_state")
        best_step = checkpoint.get("best_step")
        history = checkpoint["history"]
        start_step = checkpoint["step"]
        elapsed_offset = checkpoint["elapsed_seconds"]
        initial_val = checkpoint["initial_sampled_val_loss"]
        print(json.dumps({
            "model": args.model, "resumed_from_step": start_step,
            "params": params,
        }, ensure_ascii=False), flush=True)
    else:
        initial_val = sampled_val_loss(model, val_data, args.seq, args.batch)
        print(json.dumps({
            "model": args.model, "params": params,
            "initial_sampled_val_loss": round(initial_val, 4),
        }, ensure_ascii=False), flush=True)

    running_loss = 0.0
    running_steps = 0
    started = time.perf_counter()
    for step in range(start_step + 1, args.steps + 1):
        starts = all_starts[step - 1]
        x = torch.stack([train_data[j:j + args.seq] for j in starts]).to(device)
        y = torch.stack([train_data[j + 1:j + args.seq + 1] for j in starts]).to(device)
        logits = model(x)
        loss = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), y.reshape(-1)
        )
        if args.sink_reg:
            masses=[b.attention.last_sink_mass for b in model.blocks
                    if getattr(b,"attention",None) is not None
                    and getattr(b.attention,"last_sink_mass",None) is not None]
            if masses:
                loss = loss + args.sink_reg * torch.stack(masses).mean()
        reg_strength = getattr(model, "detail_reg_strength", 0.0)
        if reg_strength:
            loss = loss + model.detail_regularization(reg_strength)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        freq_precondition_grads(model, args.freq_precond)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        if ema_state is not None:
            with torch.no_grad():
                msd = model.state_dict()
                for k, v in ema_state.items():
                    if v.dtype.is_floating_point:
                        v.mul_(args.ema_decay).add_(msd[k].float(), alpha=1-args.ema_decay)
                    else:
                        v.copy_(msd[k])
        running_loss += loss.item()
        running_steps += 1

        if step % 100 == 0 or step == args.steps:
            elapsed = elapsed_offset + time.perf_counter() - started
            val = sampled_val_loss(model, val_data, args.seq, args.batch)
            record = {
                "step": step,
                "tokens_seen": step * args.batch * args.seq,
                "train_loss_last_100": running_loss / running_steps,
                "sampled_val_loss": val,
                "elapsed_seconds": elapsed,
                "train_tokens_per_second": step * args.batch * args.seq / elapsed,
            }
            history.append(record)
            if val < best_sampled_val:
                best_sampled_val = val
                best_step = step
                best_state = {k: v.detach().clone()
                              for k, v in model.state_dict().items()}
            print(json.dumps({"model": args.model, **{
                k: round(v, 4) if isinstance(v, float) else v
                for k, v in record.items()
            }}, ensure_ascii=False), flush=True)
            running_loss = 0.0
            running_steps = 0
            temporary = checkpoint_path.with_suffix(".tmp")
            torch.save({
                "args": {
                    "model": args.model,
                    "steps": args.steps,
                    "batch": args.batch,
                    "seq": args.seq,
                    "lr": args.lr,
                    "seed": args.seed,
                    "data_dir": str(data_dir),
                    "osc_lr_mult": args.osc_lr_mult,
            "sink_reg": args.sink_reg,
            "freq_precond": args.freq_precond,
                    "optimizer": args.optimizer,
                    "schedule": args.schedule,
                    "ema_decay": args.ema_decay,
                    "weight_decay": args.weight_decay,
                    "wd_split": args.wd_split,
                },
                "step": step,
                "elapsed_seconds": elapsed,
                "initial_sampled_val_loss": initial_val,
                "history": history,
                "state_dict": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "ema_state": ema_state,
                "best_sampled_val": best_sampled_val,
                "best_state": best_state,
                "best_step": best_step,
            }, temporary)
            temporary.replace(checkpoint_path)

    train_seconds = elapsed_offset + time.perf_counter() - started
    final_val, val_tokens_scored = full_val_loss(
        model, val_data, args.seq, args.batch
    )
    raw_final_val = final_val
    ema_final_val = None
    if ema_state is not None:
        raw_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict({k: v.to(raw_state[k].dtype) for k, v in ema_state.items()})
        ema_final_val, _ = full_val_loss(model, val_data, args.seq, args.batch)
        print(json.dumps({"raw_full_val_loss": round(raw_final_val,4),
                          "ema_full_val_loss": round(ema_final_val,4)}), flush=True)
        if ema_final_val <= raw_final_val:
            final_val = ema_final_val
        else:
            model.load_state_dict(raw_state)
    # Loss can rise then fall (escaping a local basin / saddle), and the
    # final step is not always the best point visited.  Evaluate the best
    # sampled-val checkpoint on the full validation set as a third
    # candidate alongside raw-final and EMA.
    best_full_val = None
    if best_state is not None and best_step != args.steps:
        current_state = {k: v.detach().clone()
                         for k, v in model.state_dict().items()}
        model.load_state_dict(best_state)
        best_full_val, _ = full_val_loss(model, val_data, args.seq, args.batch)
        print(json.dumps({"best_step": best_step,
                          "best_sampled_val_loss": round(best_sampled_val, 4),
                          "best_full_val_loss": round(best_full_val, 4)}),
              flush=True)
        if best_full_val < final_val:
            final_val = best_full_val
        else:
            model.load_state_dict(current_state)
    # BPB uses all validation bytes as denominator; scored tokens exclude
    # only the final partial chunk / first-token boundary effects.
    bpb = final_val * val_tokens_scored / stats["val_bytes"] / math.log(2)

    bundle = data_dir / "tokenizer.bundle"
    tokenizer = TextEncoder.load(bundle if bundle.exists() else ROOT / "tokenizer.bundle")
    generations = {}
    try:
        for prompt in ("日本語は", "人工知能は", "東京都は"):
            torch.manual_seed(123)
            if args.model.startswith("eval7"):
                text = eval7.complete(
                    model, tokenizer, prompt, device,
                    max_new_tokens=80,
                )
            elif args.model.startswith("eval8"):
                text = eval8.complete(
                    model, tokenizer, prompt, device,
                    max_new_tokens=80,
                )
            else:
                text = generate_transformer(model, tokenizer, prompt)
            generations[prompt] = text
    finally:
        tokenizer.close()

    result = {
        "model": args.model,
        "seed": args.seed,
        "params": params,
        "steps": args.steps,
        "batch": args.batch,
        "seq": args.seq,
        "learning_rate": args.lr,
        "tokens_seen": args.steps * args.batch * args.seq,
        "initial_sampled_val_loss": initial_val,
        "final_full_val_loss": final_val,
        "val_tokens_scored": val_tokens_scored,
        "bits_per_byte": bpb,
        "train_seconds": train_seconds,
        "train_tokens_per_second": args.steps * args.batch * args.seq / train_seconds,
        "history": history,
        "generations": generations,
        "data_dir": str(data_dir),
        "osc_lr_mult": args.osc_lr_mult,
            "sink_reg": args.sink_reg,
            "freq_precond": args.freq_precond,
        "optimizer": args.optimizer,
        "schedule": args.schedule,
        "ema_decay": args.ema_decay,
        "weight_decay": args.weight_decay,
        "wd_split": args.wd_split,
        "device": str(device),
        "raw_full_val_loss": raw_final_val,
        "ema_full_val_loss": ema_final_val,
        "data_stats": stats,
    }
    result_path = OUT / f"{run_name}.json"
    result_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    torch.save(
        {"model": args.model, "state_dict": model.state_dict(), "result": {
            k: v for k, v in result.items() if k != "history"
        }},
        OUT / f"{run_name}.pt",
    )
    print("FINAL " + json.dumps({
        "model": args.model,
        "params": params,
        "final_full_val_loss": round(final_val, 4),
        "bits_per_byte": round(bpb, 4),
        "train_tokens_per_second": int(result["train_tokens_per_second"]),
        "generations": generations,
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
