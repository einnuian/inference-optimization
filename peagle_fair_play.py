#!/usr/bin/env python3
"""
peagle_fair_play.py

Single-GPU "Fair-Play" Baseline, CUDA-Event Component Profiler, and Depth vs. Width
Ablation Runner for P-EAGLE Speculative Decoding.

Key upgrades over peagle_ffn.ipynb:
  1. Parameterizes Drafter over (num_layers, width) to test depth compression
     (e.g., 2 layers @ 100% FFN) alongside width compression (4 layers @ 100/75/50% FFN).
  2. Enforces single-GPU sequential execution with CPU-staged checkpoint loading
     and explicit VRAM cleanup between runs so all configurations share identical hardware.
  3. Replaces mid-loop torch.cuda.synchronize() stopwatches with zero-overhead
     torch.cuda.Event(enable_timing=True) markers for draft_ms, verify_ms, trim_ms,
     host_ms, and per-prompt TTFT / decode timestamps saved to JSONL.
  4. Supports both built-in task loaders (MT-Bench, HumanEval, GSM8K) and a custom
     30-prompt benchmarks/manifest.json file, plus the standalone drafter microbenchmark.

Example usage on Columbia Insomnia HPC:
  srun --pty -t 0-04:00 --gres=gpu:l40s:1 -c 8 --mem=64G -A edu /bin/bash
  source ~/venvs/ea_env/bin/activate
  python peagle_fair_play.py \
      --target Qwen/Qwen3-8B \
      --out /insomnia001/depts/<GROUP>/users/<UNI>/peagle_fair_play \
      --mode all
"""

import argparse
import json
import math
import os
import random
import time
from collections import Counter

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    import wandb
    HAS_WANDB = True
except ImportError:
    HAS_WANDB = False


# ---------------------------------------------------------------------------
# CLI & Experiment Configuration
# ---------------------------------------------------------------------------

def parse_configs(spec: str) -> list[tuple[int, float]]:
    """Parse '4:1.0,4:0.75,4:0.5,2:1.0' into [(4, 1.0), (4, 0.75), (4, 0.5), (2, 1.0)]."""
    configs = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        layers_s, width_s = item.split(":")
        configs.append((int(layers_s), float(width_s)))
    return configs


def parse_args():
    p = argparse.ArgumentParser(description="Fair-Play P-EAGLE Training, Profiling & Ablation Runner")
    p.add_argument("--target", type=str, default="Qwen/Qwen3-8B",
                   help="Hugging Face target model ID (e.g., Qwen/Qwen3-8B or meta-llama/Llama-3.1-8B-Instruct)")
    p.add_argument("--out", type=str, default=os.environ.get("PEAGLE_OUT", os.path.expanduser("~/peagle_ffn")),
                   help="Output directory for data, checkpoints, and JSONL timestamp logs (use scratch space on Insomnia)")
    p.add_argument("--pilot", action="store_true",
                   help="Use small pilot sample sizes (200 train, 4 eval, 128 max_new)")
    p.add_argument("--configs", type=str, default="4:1.0,4:0.75,4:0.5,2:1.0",
                   help="Comma-separated layers:width pairs to train/evaluate")
    p.add_argument("--mode", type=str, default="all",
                   choices=["data", "train", "check", "eval", "validate", "all"],
                   help="Pipeline stage(s) to execute")
    p.add_argument("--k", type=int, default=8, help="Number of draft tokens proposed per round")
    p.add_argument("--draft-vocab", type=int, default=32000, help="Size of pruned draft vocabulary")
    p.add_argument("--anchors", type=int, default=32, help="Anchor groups per training sequence")
    p.add_argument("--accum", type=int, default=4, help="Gradient accumulation steps")
    p.add_argument("--lr", type=float, default=3e-4, help="Peak AdamW learning rate")
    p.add_argument("--warmup", type=int, default=50, help="Warmup optimizer updates")
    p.add_argument("--repeats", type=int, default=3, help="Timed repetitions per benchmark pass")
    p.add_argument("--max-new", type=int, default=None, help="Override MAX_NEW tokens generated per prompt")
    p.add_argument("--manifest", type=str, default=None,
                   help="Optional path to benchmarks/manifest.json for exact 30-prompt midpoint evaluation")
    p.add_argument("--wandb-project", type=str, default="peagle-fair-play", help="Weights & Biases project name")
    p.add_argument("--no-wandb", action="store_true", help="Disable Weights & Biases logging")
    return p.parse_args()


def cfg_tag(num_layers: int, width: float) -> str:
    return f"L{num_layers}_W{int(round(width * 100))}"


def cfg_label(num_layers: int, width: float) -> str:
    return f"P-EAGLE {num_layers}L-{int(round(width * 100))}%"


def checkpoint_path(out_dir: str, num_layers: int, width: float) -> str:
    """Return checkpoint path, falling back to legacy 4-layer filename if present."""
    new_path = os.path.join(out_dir, f"drafter_{cfg_tag(num_layers, width)}.pt")
    if os.path.exists(new_path):
        return new_path
    if num_layers == 4:
        legacy_path = os.path.join(out_dir, f"drafter_{int(round(width * 100))}.pt")
        if os.path.exists(legacy_path):
            return legacy_path
    return new_path


# ---------------------------------------------------------------------------
# Drafter Architecture (Parameterized by num_layers and FFN width)
# ---------------------------------------------------------------------------

def apply_rope(x: torch.Tensor, pos: torch.Tensor, rope_base: float) -> torch.Tensor:
    """Rotary position embedding. x: (1, heads, T, head_dim); pos: (T,)."""
    half = x.shape[-1] // 2
    freq = rope_base ** (-torch.arange(half, device=x.device, dtype=torch.float32) / half)
    angle = pos[:, None].float() * freq[None, :]
    cos, sin = angle.cos().to(x.dtype), angle.sin().to(x.dtype)
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class RMSNorm(nn.Module):
    def __init__(self, size: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x32 = x.float()
        x32 = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x32 * self.weight.float()).to(x.dtype)


class DrafterLayer(nn.Module):
    """Llama/Qwen-style decoder layer with GQA attention and gated SwiGLU FFN."""
    def __init__(self, hidden_size: int, ffn_size: int, num_heads: int, num_kv_heads: int,
                 head_dim: int, rope_base: float):
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.rope_base = rope_base

        self.norm1 = RMSNorm(hidden_size)
        self.norm2 = RMSNorm(hidden_size)
        self.q = nn.Linear(hidden_size, num_heads * head_dim, bias=False)
        self.k = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.v = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.o = nn.Linear(num_heads * head_dim, hidden_size, bias=False)
        self.gate = nn.Linear(hidden_size, ffn_size, bias=False)
        self.up = nn.Linear(hidden_size, ffn_size, bias=False)
        self.down = nn.Linear(ffn_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor, pos: torch.Tensor, mask: torch.Tensor, cache=None) -> torch.Tensor:
        T = x.shape[1]
        h = self.norm1(x)
        q = self.q(h).view(1, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k(h).view(1, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v(h).view(1, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        q = apply_rope(q, pos, self.rope_base)
        k = apply_rope(k, pos, self.rope_base)

        if cache is not None:
            if cache[0] is not None:
                k = torch.cat([cache[0], k], dim=2)
                v = torch.cat([cache[1], v], dim=2)
            cache[0], cache[1] = k, v

        k_rep = k.repeat_interleave(self.num_heads // self.num_kv_heads, dim=1)
        v_rep = v.repeat_interleave(self.num_heads // self.num_kv_heads, dim=1)
        attn = F.scaled_dot_product_attention(q, k_rep, v_rep, attn_mask=mask)
        x = x + self.o(attn.transpose(1, 2).reshape(1, T, self.num_heads * self.head_dim))
        h = self.norm2(x)
        return x + self.down(F.silu(self.gate(h)) * self.up(h))


class Drafter(nn.Module):
    def __init__(self, width: float, num_layers: int, hidden_size: int, base_ffn: int,
                 num_heads: int, num_kv_heads: int, head_dim: int, rope_base: float,
                 embed_layer: nn.Module, draft_head: torch.Tensor):
        super().__init__()
        self.num_layers = num_layers
        self.width = width
        self.hidden_size = hidden_size
        self.ffn = int(round(base_ffn * width / 128)) * 128
        self.embed_layer = embed_layer
        self.register_buffer("draft_head", draft_head, persistent=False)

        self.norm_h = RMSNorm(hidden_size)
        self.norm_e = RMSNorm(hidden_size)
        self.fc = nn.Linear(2 * hidden_size, hidden_size, bias=False)
        self.h_shared = nn.Parameter(torch.randn(hidden_size) * 0.02)
        self.e_mask = nn.Parameter(torch.randn(hidden_size) * 0.02)
        self.layers = nn.ModuleList([
            DrafterLayer(hidden_size, self.ffn, num_heads, num_kv_heads, head_dim, rope_base)
            for _ in range(num_layers)
        ])
        self.norm_out = RMSNorm(hidden_size)

        for name, p in self.named_parameters():
            if p.dim() == 2:
                std = 0.02 / math.sqrt(2 * num_layers) if name.endswith(("o.weight", "down.weight")) else 0.02
                nn.init.normal_(p, std=std)

    def slots(self, features: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        auto = torch.is_autocast_enabled()
        dtype = features.dtype if auto else self.fc.weight.dtype
        features = features.to(dtype)
        e = self.embed_layer(tokens).to(dtype)
        return self.fc(torch.cat([self.norm_h(features), self.norm_e(e)], dim=-1))

    def placeholder(self) -> torch.Tensor:
        both = torch.cat([self.norm_h(self.h_shared), self.norm_e(self.e_mask)])
        return self.fc(both)

    def run(self, x: torch.Tensor, pos: torch.Tensor, mask: torch.Tensor, cache=None) -> torch.Tensor:
        for i, layer in enumerate(self.layers):
            x = layer(x, pos, mask, None if cache is None else cache[i])
        return self.norm_out(x)

    def logits_of(self, y: torch.Tensor) -> torch.Tensor:
        return (y @ self.draft_head.to(y.dtype).T).float()


def new_cache(drafter: Drafter):
    return [[None, None] for _ in range(drafter.num_layers)]


def cache_len(cache) -> int:
    return 0 if cache[0][0] is None else cache[0][0].shape[2]


def crop_cache(cache, length: int):
    for c in cache:
        c[0] = c[0][:, :, :length]
        c[1] = c[1][:, :, :length]


# ---------------------------------------------------------------------------
# Training View & Decoding View
# ---------------------------------------------------------------------------

def training_view(drafter: Drafter, features: torch.Tensor, ids: torch.Tensor,
                  answer_start: int, anchors: list[int], k_draft: int, t2d: torch.Tensor):
    L, R, A = len(ids), len(ids) - 1, len(anchors)
    D = drafter.hidden_size
    real = drafter.slots(features[:R], ids[1:])
    x = torch.cat([real, drafter.placeholder().expand(A * (k_draft - 1), D)])[None]

    group_anchor = torch.tensor(anchors, dtype=torch.long, device=ids.device).repeat_interleave(k_draft - 1)
    step = torch.arange(1, k_draft, device=ids.device).repeat(A)
    pos = torch.cat([torch.arange(R, device=ids.device), group_anchor + step])

    T = R + A * (k_draft - 1)
    mask = torch.zeros(T, T, dtype=torch.bool, device=ids.device)
    mask[:R, :R] = torch.ones(R, R, dtype=torch.bool, device=ids.device).tril()
    mask[R:, :R] = torch.arange(R, device=ids.device)[None, :] <= group_anchor[:, None]
    same_group = torch.arange(A, device=ids.device).repeat_interleave(k_draft - 1)
    same = same_group[:, None] == same_group[None, :]
    mask[R:, R:] = same & (step[None, :] <= step[:, None])

    targets = torch.cat([ids[2:], ids.new_zeros(1)]) if R > 0 else ids[:0]
    real_labels = torch.where(torch.arange(R, device=ids.device) + 2 < L, targets, -1)
    real_labels[:max(answer_start - 2, 0)] = -1
    ph_labels = ids[group_anchor + 2 + step]
    labels = torch.cat([real_labels, ph_labels])
    labels = torch.where(labels >= 0, t2d[labels.clamp(min=0)], -1)

    y = drafter.run(x, pos, mask)
    return drafter.logits_of(y[0]), labels


@torch.no_grad()
def draft_step(drafter: Drafter, cache, features: torch.Tensor, next_tokens: torch.Tensor,
               k_draft: int, d2t: torch.Tensor) -> torch.Tensor:
    n, start = len(next_tokens), cache_len(cache)
    D = drafter.hidden_size
    x = torch.cat([drafter.slots(features, next_tokens),
                   drafter.placeholder().expand(k_draft - 1, D)])[None]
    pos = torch.arange(start, start + n + k_draft - 1, device=x.device)
    q = torch.arange(n + k_draft - 1, device=x.device)[:, None]
    keys = torch.arange(start + n + k_draft - 1, device=x.device)[None, :]
    mask = keys <= start + q
    y = drafter.run(x, pos, mask, cache)
    crop_cache(cache, start + n)
    guesses = drafter.logits_of(y[0, n - 1:]).argmax(-1)
    return d2t[guesses]


# ---------------------------------------------------------------------------
# Main Runner Class
# ---------------------------------------------------------------------------

class FairPlayExperiment:
    def __init__(self, args):
        self.args = args
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.configs = parse_configs(args.configs)

        self.n_train = 200 if args.pilot else 3000
        self.epochs = 1 if args.pilot else 2
        self.max_prompt = 256
        self.max_answer = 512
        self.n_eval = 4 if args.pilot else 20
        self.max_new = args.max_new if args.max_new is not None else (128 if args.pilot else 256)
        self.n_val = 50 if args.pilot else 300
        self.n_check = 4 if args.pilot else 20
        self.n_task = 4 if args.pilot else 20

        self.out_dir = args.out + ("_pilot" if args.pilot and not args.out.endswith("_pilot") else "")
        os.makedirs(self.out_dir, exist_ok=True)
        if os.path.abspath(self.out_dir).startswith(os.path.expanduser("~")):
            print(f"[WARNING] OUT={self.out_dir} is inside your home directory. "
                  f"On Insomnia HPC, move OUT to scratch (/insomnia001/depts/...) to avoid quota errors.")

        self.use_wandb = (not args.no_wandb) and HAS_WANDB
        self.gpu_name = torch.cuda.get_device_name(0) if self.dev == "cuda" else "cpu"
        print(f"Device: {self.dev} ({self.gpu_name}) | Target: {args.target} | OUT: {self.out_dir}")

        self.tok = AutoTokenizer.from_pretrained(args.target)
        self.target = AutoModelForCausalLM.from_pretrained(
            args.target, dtype=torch.bfloat16
        ).to(self.dev).eval()
        self.target.requires_grad_(False)

        cfg = self.target.config
        self.D = cfg.hidden_size
        self.FFN = cfg.intermediate_size
        self.HEADS = cfg.num_attention_heads
        self.KV_HEADS = cfg.num_key_value_heads
        self.HEAD_DIM = getattr(cfg, "head_dim", self.D // self.HEADS)
        self.ROPE_BASE = float(getattr(cfg, "rope_theta", 500000.0))
        self.EMBED = self.target.get_input_embeddings()

        eos = self.target.generation_config.eos_token_id
        self.EOS = set(eos if isinstance(eos, list) else [eos])
        pad = self.tok.convert_tokens_to_ids("<|finetune_right_pad_id|>")
        if pad is None or pad == self.tok.unk_token_id:
            pad = self.tok.eos_token_id
        self.PAD = pad

        self.data = []
        self.val = []
        self.D2T = None
        self.T2D = None
        self.HEAD = None

    def sync(self):
        if self.dev == "cuda":
            torch.cuda.synchronize()

    def chat_ids(self, text: str) -> list[int]:
        return self.tok.apply_chat_template(
            [{"role": "user", "content": text}], add_generation_prompt=True
        )

    @torch.no_grad()
    def target_step(self, ids: torch.Tensor, cache):
        out = self.target.model(input_ids=ids, past_key_values=cache, use_cache=True)
        features = out.last_hidden_state
        return features, self.target.lm_head(features).float(), out.past_key_values

    def build_drafter(self, num_layers: int, width: float) -> Drafter:
        return Drafter(
            width=width,
            num_layers=num_layers,
            hidden_size=self.D,
            base_ffn=self.FFN,
            num_heads=self.HEADS,
            num_kv_heads=self.KV_HEADS,
            head_dim=self.HEAD_DIM,
            rope_base=self.ROPE_BASE,
            embed_layer=self.EMBED,
            draft_head=self.HEAD,
        )

    def load_drafter(self, num_layers: int, width: float) -> Drafter:
        """Load drafter weights via CPU staging so optimizer state never touches VRAM."""
        path = checkpoint_path(self.out_dir, num_layers, width)
        if not os.path.exists(path):
            raise FileNotFoundError(f"Checkpoint not found: {path}. Run --mode train first.")
        m = self.build_drafter(num_layers, width)
        state = torch.load(path, map_location="cpu")
        m.load_state_dict(state["drafter"], strict=True)
        del state
        return m.to(self.dev, dtype=torch.bfloat16).eval()

    # -----------------------------------------------------------------------
    # Step 1 & 2: Data Generation & Draft Vocabulary
    # -----------------------------------------------------------------------

    def prepare_data_and_vocab(self):
        data_path = os.path.join(self.out_dir, "train_data.jsonl")
        n_rows = self.n_train + self.n_val

        def load_rows(p):
            return [json.loads(line) for line in open(p)] if os.path.exists(p) else []

        existing = load_rows(data_path)
        if len(existing) < n_rows:
            print(f"Generating {n_rows - len(existing)} target responses...")
            rows = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft")
            rows = rows.shuffle(seed=0).select(range(3 * n_rows))
            prompts = []
            for row in rows:
                ids = self.chat_ids(row["messages"][0]["content"])
                if len(ids) <= self.max_prompt:
                    prompts.append(ids)
                if len(prompts) == n_rows:
                    break

            batch = 4
            for i in range(len(existing), len(prompts), batch):
                chunk = prompts[i:i + batch]
                w = max(len(p) for p in chunk)
                x = torch.full((len(chunk), w), self.PAD, dtype=torch.long)
                mask = torch.zeros_like(x)
                for j, p in enumerate(chunk):
                    x[j, w - len(p):] = torch.tensor(p)
                    mask[j, w - len(p):] = 1
                with torch.no_grad():
                    out = self.target.generate(
                        input_ids=x.to(self.dev),
                        attention_mask=mask.to(self.dev),
                        max_new_tokens=self.max_answer,
                        do_sample=False,
                        temperature=None,
                        top_p=None,
                        pad_token_id=self.PAD,
                    )
                with open(data_path, "a") as f:
                    for j, p in enumerate(chunk):
                        answer = []
                        for t in out[j, w:].tolist():
                            answer.append(t)
                            if t in self.EOS:
                                break
                        f.write(json.dumps({"prompt": p, "answer": answer}) + "\n")
                print(f"  {min(i + batch, len(prompts))} / {len(prompts)} answers written")

        all_rows = load_rows(data_path)
        self.data = all_rows[:self.n_train]
        self.val = all_rows[self.n_train:n_rows]

        counts = Counter(t for r in self.data for t in r["answer"])
        keep = [t for t, _ in counts.most_common(self.args.draft_vocab)]
        keep += [t for t in self.EOS if t not in keep]
        self.D2T = torch.tensor(keep, device=self.dev)
        self.T2D = torch.full((self.target.config.vocab_size,), -1, dtype=torch.long, device=self.dev)
        self.T2D[self.D2T] = torch.arange(len(keep), device=self.dev)
        self.HEAD = self.target.lm_head.weight[self.D2T].detach().clone()
        covered = sum(counts[t] for t in keep) / max(sum(counts.values()), 1)
        print(f"Loaded {len(self.data)} train / {len(self.val)} val examples | "
              f"Draft vocab: {len(keep)} tokens ({100 * covered:.2f}% coverage)")

    # -----------------------------------------------------------------------
    # Step 3: Train All Configurations (including 2-layer depth ablation)
    # -----------------------------------------------------------------------

    def anchors_for(self, ids_len: int, answer_start: int, seed: int) -> list[int]:
        low, high = max(answer_start - 2, 0), ids_len - self.args.k - 2
        if high < low:
            return []
        choices = list(range(low, high + 1))
        random.Random(seed).shuffle(choices)
        return sorted(choices[:self.args.anchors])

    def lr_at(self, update: int, total: int) -> float:
        warm = min(1.0, (update + 1) / self.args.warmup)
        return self.args.lr * warm * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * update / max(total, 1))))

    def train_config(self, num_layers: int, width: float):
        tag = cfg_tag(num_layers, width)
        path = checkpoint_path(self.out_dir, num_layers, width)
        torch.manual_seed(0)
        drafter = self.build_drafter(num_layers, width).to(self.dev)
        opt = torch.optim.AdamW(
            drafter.parameters(), lr=self.args.lr, betas=(0.9, 0.95),
            weight_decay=0.0, fused=(self.dev == "cuda")
        )
        total = self.epochs * len(self.data) // self.args.accum
        update = 0
        if os.path.exists(path):
            state = torch.load(path, map_location=self.dev)
            drafter.load_state_dict(state["drafter"])
            if "opt" in state:
                opt.load_state_dict(state["opt"])
            update = state.get("update", total)
            del state

        if update >= total:
            print(f"[{tag}] Already trained ({update}/{total} updates) -> {path}")
            del drafter, opt
            torch.cuda.empty_cache()
            return

        run = None
        if self.use_wandb:
            run = wandb.init(
                project=self.args.wandb_project,
                name=f"train_{tag}",
                config={"num_layers": num_layers, "width": width, "K": self.args.k,
                        "n_train": len(self.data), "epochs": self.epochs, "lr": self.args.lr,
                        "anchors": self.args.anchors, "gpu": self.gpu_name},
                reinit=True,
            )

        orders = [random.Random(e).sample(range(len(self.data)), len(self.data)) for e in range(self.epochs)]
        start = time.time()
        while update < total:
            stats = Counter()
            for micro in range(self.args.accum):
                k_idx = update * self.args.accum + micro
                row_idx = orders[k_idx // len(self.data)][k_idx % len(self.data)]
                row = self.data[row_idx]
                ids = torch.tensor(row["prompt"] + row["answer"], device=self.dev)
                features = self.load_cached_features(row_idx)
                anchors = self.anchors_for(len(ids), len(row["prompt"]), seed=k_idx)
                with torch.autocast(self.dev, dtype=torch.bfloat16, enabled=(self.dev == "cuda")):
                    logits, labels = training_view(
                        drafter, features, ids, len(row["prompt"]), anchors, self.args.k, self.T2D
                    )
                keep = labels >= 0
                loss = F.cross_entropy(logits[keep], labels[keep])
                (loss / self.args.accum).backward()

                hit = (logits.argmax(-1) == labels) & keep
                n_real = len(ids) - 1
                stats["loss"] += loss.item() / self.args.accum
                stats["real_hits"] += hit[:n_real].sum().item()
                stats["real_n"] += keep[:n_real].sum().item()
                stats["ph_hits"] += hit[n_real:].sum().item()
                stats["ph_n"] += keep[n_real:].sum().item()

            for g in opt.param_groups:
                g["lr"] = self.lr_at(update, total)
            torch.nn.utils.clip_grad_norm_(drafter.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            update += 1

            log = {
                "loss": stats["loss"],
                "lr": self.lr_at(update - 1, total),
                "acc_slot1": stats["real_hits"] / max(stats["real_n"], 1),
                "acc_placeholders": stats["ph_hits"] / max(stats["ph_n"], 1),
            }
            if run is not None:
                run.log(log, step=update)
            if update % 25 == 0 or update == total:
                peak_gb = torch.cuda.max_memory_allocated() / 1e9 if self.dev == "cuda" else 0.0
                print(f"[{tag}] update {update}/{total} | loss {log['loss']:.3f} | "
                      f"acc1 {log['acc_slot1']:.2f} | acc2-{self.args.k} {log['acc_placeholders']:.2f} | "
                      f"{time.time() - start:.0f}s | {peak_gb:.1f} GB peak")
            if update % 100 == 0 or update == total:
                save_path = os.path.join(self.out_dir, f"drafter_{tag}.pt")
                torch.save({"drafter": drafter.state_dict(), "opt": opt.state_dict(), "update": update}, save_path)

        if run is not None:
            run.finish()
        del drafter, opt
        torch.cuda.empty_cache()

    def ensure_feature_cache(self):
        import json
        bin_path = os.path.join(self.out_dir, "train_features.bf16")
        meta_path = os.path.join(self.out_dir, "train_features_meta.json")
        total_tokens = sum(len(r["prompt"]) + len(r["answer"]) for r in self.data)
        dtype_map = {
            "torch.bfloat16": torch.bfloat16,
            "torch.float16": torch.float16,
            "torch.float32": torch.float32,
        }

        if os.path.exists(bin_path) and os.path.exists(meta_path):
            with open(meta_path) as mf:
                meta = json.load(mf)
            if meta.get("n_rows") == len(self.data) and meta.get("total_tokens") == total_tokens:
                self._feat_index = meta["index"]
                self._feat_dim = meta["dim"]
                self._feat_dtype = dtype_map[meta["dtype"]]
                self._feat_fh = open(bin_path, "rb")
                print(f"[cache] Reusing {bin_path} ({meta['n_rows']} rows, {total_tokens} tokens, dim={self._feat_dim})")
                return

        tmp_bin = bin_path + ".tmp"
        tmp_meta = meta_path + ".tmp"
        self.target.lm_head.cpu()
        torch.cuda.empty_cache()
        index = []
        offset = 0
        dim = None
        orig_dtype = None
        t0 = time.time()
        print(f"[cache] Computing last_hidden_state once for {len(self.data)} rows ({total_tokens} tokens)...")
        try:
            with open(tmp_bin, "wb") as bf:
                for i, row in enumerate(self.data):
                    ids = torch.tensor(row["prompt"] + row["answer"], device=self.dev)
                    with torch.no_grad():
                        feats = self.target.model(input_ids=ids[None], use_cache=False).last_hidden_state[0]
                    if orig_dtype is None:
                        orig_dtype = str(feats.dtype)
                        dim = int(feats.shape[1])
                        print(f"[cache] Feature dtype={orig_dtype}, dim={dim}")
                    raw = feats.detach().to(device="cpu", dtype=torch.bfloat16).reshape(-1).view(torch.uint8).numpy()
                    bf.write(memoryview(raw))
                    nbytes = int(raw.nbytes)
                    index.append([offset, int(feats.shape[0])])
                    offset += nbytes
                    if (i + 1) % 200 == 0 or (i + 1) == len(self.data):
                        el = time.time() - t0
                        eta = el / (i + 1) * (len(self.data) - (i + 1))
                        print(f"[cache] {i + 1}/{len(self.data)} | {offset / 1e9:.2f} GB | {el:.0f}s elapsed | ETA {eta:.0f}s")
            meta = {
                "n_rows": len(self.data),
                "total_tokens": total_tokens,
                "dim": dim,
                "dtype": orig_dtype,
                "index": index,
            }
            with open(tmp_meta, "w") as mf:
                json.dump(meta, mf)
            os.replace(tmp_bin, bin_path)
            os.replace(tmp_meta, meta_path)
        finally:
            self.target.lm_head.to(self.dev)

        self._feat_index = index
        self._feat_dim = dim
        self._feat_dtype = dtype_map[orig_dtype]
        self._feat_fh = open(bin_path, "rb")
        print(f"[cache] Saved {bin_path} ({offset / 1e9:.2f} GB)")

    def load_cached_features(self, row_idx: int):
        offset, length = self._feat_index[row_idx]
        buf = bytearray(length * self._feat_dim * 2)
        self._feat_fh.seek(offset)
        nread = self._feat_fh.readinto(buf)
        assert nread == len(buf), f"Short read for row {row_idx}: {nread} != {len(buf)}"
        return torch.frombuffer(buf, dtype=torch.bfloat16).view(length, self._feat_dim).to(self.dev, dtype=self._feat_dtype)

    def train_all(self):
        self.ensure_feature_cache()
        self.target.cpu()
        torch.cuda.empty_cache()
        alloc = torch.cuda.memory_allocated() / 1e9 if self.dev == "cuda" else 0.0
        print(f"[train] Offloaded target to CPU. GPU allocated before training: {alloc:.2f} GB")
        try:
            for num_layers, width in self.configs:
                self.train_config(num_layers, width)
        finally:
            if getattr(self, "_feat_fh", None) is not None:
                self._feat_fh.close()
                self._feat_fh = None
            if self.args.mode != "train":
                self.target.to(self.dev)

    # -----------------------------------------------------------------------
    # Step 4: Consistency & Losslessness Checks
    # -----------------------------------------------------------------------

    @torch.no_grad()
    def check_views(self, drafter: Drafter, features: torch.Tensor, ids: torch.Tensor,
                    answer_start: int, anchor: int, borders: list[int]):
        logits, _ = training_view(drafter, features, ids, answer_start, [anchor], self.args.k, self.T2D)
        R = len(ids) - 1
        train_guess = self.D2T[torch.cat([logits[anchor:anchor + 1], logits[R:]]).argmax(-1)]
        cache = new_cache(drafter)
        decode_guess = None
        for a, b in zip(borders[:-1], borders[1:]):
            decode_guess = draft_step(drafter, cache, features[a:b], ids[a + 1:b + 1], self.args.k, self.D2T)
        return train_guess.tolist(), decode_guess.tolist()

    def run_checks(self):
        total = self.epochs * len(self.data) // self.args.accum
        for num_layers, width in self.configs:
            tag = cfg_tag(num_layers, width)
            m = self.load_drafter(num_layers, width)
            state = torch.load(checkpoint_path(self.out_dir, num_layers, width), map_location="cpu", mmap=True)
            n_params = sum(p.numel() for p in m.parameters())
            n_ffn = sum(p.numel() for name, p in m.named_parameters()
                        if name.endswith(("gate.weight", "up.weight", "down.weight")))
            print(f"[{tag}] ffn={m.ffn}, updates={state.get('update', total)}/{total}, "
                  f"total_params={n_params / 1e6:.1f}M, ffn_params={n_ffn / 1e6:.1f}M")
            del state, m
            torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # Zero-Overhead CUDA Event Decoding & Per-Prompt Timestamps
    # -----------------------------------------------------------------------

    @torch.no_grad()
    def standard_decode(self, prompt: list[int], max_new: int):
        self.sync()
        t_start = time.perf_counter()
        _, logits, cache = self.target_step(torch.tensor([prompt], device=self.dev), None)
        out = [logits[0, -1].argmax().item()]
        self.sync()
        t_first = time.perf_counter()

        while len(out) < max_new and out[-1] not in self.EOS:
            _, logits, cache = self.target_step(torch.tensor([[out[-1]]], device=self.dev), cache)
            out.append(logits[0, -1].argmax().item())

        self.sync()
        t_end = time.perf_counter()
        timing = {
            "ttft_ms": (t_first - t_start) * 1000.0,
            "decode_ms": (t_end - t_first) * 1000.0,
            "total_ms": (t_end - t_start) * 1000.0,
            "tokens": len(out),
        }
        return out, [], timing

    @torch.no_grad()
    def speculative_decode(self, prompt: list[int], drafter: Drafter, max_new: int):
        K = self.args.k
        self.sync()
        t_start = time.perf_counter()
        ids = torch.tensor([prompt], device=self.dev)
        features, logits, cache = self.target_step(ids, None)
        toks = torch.cat([ids[0], logits[0, -1:].argmax(-1)])
        self.sync()
        t_first = time.perf_counter()

        feats, nexts = features[0], toks[1:]
        dcache, accepted = new_cache(drafter), []
        round_events, round_host_s = [], []

        while len(toks) - len(prompt) < max_new and toks[-1].item() not in self.EOS:
            t_r0 = time.perf_counter()
            if self.dev == "cuda":
                e0 = torch.cuda.Event(enable_timing=True)
                e1 = torch.cuda.Event(enable_timing=True)
                e2 = torch.cuda.Event(enable_timing=True)
                e3 = torch.cuda.Event(enable_timing=True)
                e0.record()

            guesses = draft_step(drafter, dcache, feats, nexts, K, self.D2T)
            if self.dev == "cuda":
                e1.record()

            block = torch.cat([toks[-1:], guesses])[None]
            features, logits, cache = self.target_step(block, cache)
            if self.dev == "cuda":
                e2.record()

            choice = logits[0].argmax(-1)
            a = 0
            while a < K and guesses[a] == choice[a]:
                a += 1
            new = torch.cat([guesses[:a], choice[a:a + 1]])
            cache.crop(len(toks) + a)
            feats, nexts = features[0, :a + 1], new
            toks = torch.cat([toks, new])
            if self.dev == "cuda":
                e3.record()
                round_events.append((e0, e1, e2, e3))

            accepted.append(a)
            round_host_s.append(time.perf_counter() - t_r0)

        self.sync()
        t_end = time.perf_counter()

        if self.dev == "cuda" and round_events:
            draft_ms = sum(e0.elapsed_time(e1) for e0, e1, _, _ in round_events)
            verify_ms = sum(e1.elapsed_time(e2) for _, e1, e2, _ in round_events)
            trim_ms = sum(e2.elapsed_time(e3) for _, _, e2, e3 in round_events)
        else:
            draft_ms = verify_ms = trim_ms = 0.0

        gpu_ms = draft_ms + verify_ms + trim_ms
        host_ms = max(0.0, sum(round_host_s) * 1000.0 - gpu_ms)

        out = toks[len(prompt):].tolist()
        for i, t in enumerate(out):
            if t in self.EOS:
                out = out[:i + 1]
                break
        out = out[:max_new]

        timing = {
            "ttft_ms": (t_first - t_start) * 1000.0,
            "decode_ms": (t_end - t_first) * 1000.0,
            "total_ms": (t_end - t_start) * 1000.0,
            "cycles": len(accepted),
            "tokens": len(out),
            "draft_ms": draft_ms,
            "verify_ms": verify_ms,
            "trim_ms": trim_ms,
            "host_ms": host_ms,
        }
        return out, accepted, timing

    # -----------------------------------------------------------------------
    # Step 5: Single-GPU Fair-Play Evaluation
    # -----------------------------------------------------------------------

    def load_prompts(self, task_name: str, n: int) -> list[list[int]]:
        if self.args.manifest and os.path.exists(self.args.manifest):
            manifest = json.load(open(self.args.manifest))
            items = manifest if isinstance(manifest, list) else manifest.get("prompts", [])
            if task_name != "manifest":
                items = [x for x in items if x.get("benchmark") == task_name]
            prompts = []
            for item in items:
                if "input_ids" in item:
                    prompts.append(item["input_ids"])
                elif "prompt" in item:
                    prompts.append(self.chat_ids(item["prompt"]))
            if prompts:
                return prompts

        if task_name == "MT-Bench":
            rows = load_dataset("HuggingFaceH4/mt_bench_prompts", split="train")
            step = max(1, len(rows) // n)
            return [self.chat_ids(rows[i]["prompt"][0]) for i in range(0, len(rows), step)][:n]
        if task_name == "HumanEval":
            rows = load_dataset("openai/openai_humaneval", split="test").select(range(n))
            return [self.chat_ids("Complete this Python function.\n\n" + r["prompt"]) for r in rows]
        if task_name == "GSM8K":
            rows = load_dataset("openai/gsm8k", "main", split="test").select(range(n))
            return [self.chat_ids(r["question"]) for r in rows]
        raise ValueError(f"Unknown task_name: {task_name}")

    def run_fair_play_eval(self, prompts: list[list[int]], task_name: str = "MT-Bench"):
        K = self.args.k
        repeats = self.args.repeats
        records = []
        summary_rows = []

        # 1. Warmup + Standard AR Reference
        for _ in range(2):
            self.standard_decode(prompts[0], self.max_new)

        ar_speeds, ar_timings, ref_outputs = [], [], []
        for rep in range(repeats):
            self.sync()
            t0 = time.perf_counter()
            n_tok = 0
            for idx, p in enumerate(prompts):
                out, _, tm = self.standard_decode(p, self.max_new)
                if rep == 0:
                    ref_outputs.append(out)
                n_tok += len(out)
                ar_timings.append(tm)
                records.append({
                    "task": task_name, "setup": "standard", "rep": rep,
                    "prompt_idx": idx, "gpu": self.gpu_name, **tm
                })
            self.sync()
            ar_speeds.append(n_tok / (time.perf_counter() - t0))

        base_tps = sum(ar_speeds) / repeats
        summary_rows.append({
            "task": task_name,
            "setup": "standard",
            "tok/s": base_tps,
            "spread": max(ar_speeds) - min(ar_speeds),
            "speedup": 1.0,
            "ttft_ms": sum(t["ttft_ms"] for t in ar_timings) / len(ar_timings),
        })

        # 2. Evaluate each (num_layers, width) drafter sequentially on the exact same GPU
        for num_layers, width in self.configs:
            label = cfg_label(num_layers, width)
            m = self.load_drafter(num_layers, width)
            for _ in range(2):
                self.speculative_decode(prompts[0], m, self.max_new)

            speeds, all_acc, all_tm, exact_matches = [], [], [], 0
            for rep in range(repeats):
                self.sync()
                t0 = time.perf_counter()
                n_tok = 0
                for idx, p in enumerate(prompts):
                    out, acc, tm = self.speculative_decode(p, m, self.max_new)
                    if rep == 0 and out == ref_outputs[idx]:
                        exact_matches += 1
                    n_tok += len(out)
                    all_acc += acc
                    all_tm.append(tm)
                    records.append({
                        "task": task_name, "setup": label, "layers": num_layers, "width": width,
                        "rep": rep, "prompt_idx": idx, "gpu": self.gpu_name,
                        "C": 1.0 + sum(acc) / max(len(acc), 1), **tm
                    })
                self.sync()
                speeds.append(n_tok / (time.perf_counter() - t0))

            tot_cycles = max(sum(t["cycles"] for t in all_tm), 1)
            mean_tps = sum(speeds) / repeats
            row = {
                "task": task_name,
                "setup": label,
                "layers": num_layers,
                "width": width,
                "tok/s": mean_tps,
                "spread": max(speeds) - min(speeds),
                "speedup": mean_tps / base_tps,
                "C": 1.0 + sum(all_acc) / tot_cycles,
                "draft_ms": sum(t["draft_ms"] for t in all_tm) / tot_cycles,
                "verify_ms": sum(t["verify_ms"] for t in all_tm) / tot_cycles,
                "trim_ms": sum(t["trim_ms"] for t in all_tm) / tot_cycles,
                "host_ms": sum(t["host_ms"] for t in all_tm) / tot_cycles,
                "ttft_ms": sum(t["ttft_ms"] for t in all_tm) / len(all_tm),
                "exact_match": f"{exact_matches}/{len(prompts)}",
            }
            for i in range(1, K + 1):
                row[f"a{i}"] = sum(a >= i for a in all_acc) / tot_cycles
            summary_rows.append(row)

            del m
            torch.cuda.empty_cache()

        # Print formatted table + speed equation diagnostics
        print(f"\n=== Fair-Play Single-GPU Results: {task_name} ({self.gpu_name}) ===")
        print(f"{'Setup':18}{'tok/s':>8}{'±':>6}{'Speedup':>9}{'C':>6}{'a1':>6}{'a2':>6}"
              f"{'draft_ms':>10}{'verify_ms':>11}{'trim_ms':>9}{'host_ms':>9}{'Match':>8}")
        for r in summary_rows:
            line = f"{r['setup']:18}{r['tok/s']:8.1f}{r['spread']:6.1f}{r['speedup']:9.2f}"
            if "C" in r:
                line += (f"{r['C']:6.2f}{r['a1']:6.2f}{r['a2']:6.2f}"
                         f"{r['draft_ms']:10.2f}{r['verify_ms']:11.2f}"
                         f"{r['trim_ms']:9.2f}{r['host_ms']:9.2f}{r['exact_match']:>8}")
            print(line)

        ref_row = next((r for r in summary_rows if r.get("layers") == 4 and r.get("width") == 1.0), None)
        if ref_row is not None:
            ref_cycle = ref_row["draft_ms"] + ref_row["verify_ms"] + ref_row["trim_ms"] + ref_row["host_ms"]
            print("\n--- Speed Equation vs. P-EAGLE 4L-100% ---")
            for r in summary_rows:
                if "C" not in r:
                    continue
                cyc = r["draft_ms"] + r["verify_ms"] + r["trim_ms"] + r["host_ms"]
                print(f"{r['setup']:18} | cycle {cyc:6.2f} ms ({100*(cyc/ref_cycle - 1):+5.1f}%) | "
                      f"C {r['C']:.2f} ({100*(r['C']/ref_row['C'] - 1):+5.1f}%) | "
                      f"draft {r['draft_ms']:.2f} ms ({100*(r['draft_ms']/ref_row['draft_ms'] - 1):+5.1f}%) | "
                      f"pred {1000 * r['C'] / cyc:5.1f} tok/s")

        jsonl_path = os.path.join(self.out_dir, f"timestamps_{task_name.lower().replace('-', '_')}.jsonl")
        with open(jsonl_path, "w") as f:
            for rec in records:
                f.write(json.dumps(rec) + "\n")
        json.dump(summary_rows, open(os.path.join(self.out_dir, f"summary_{task_name.lower().replace('-', '_')}.json"), "w"), indent=2)
        return summary_rows

    # -----------------------------------------------------------------------
    # Step 6.3: Standalone Drafter Microbenchmark (CUDA Event Timed)
    # -----------------------------------------------------------------------

    @torch.no_grad()
    def benchmark_drafter_alone(self, repeats: int = 100):
        print(f"\n=== Standalone Drafter Latency ({self.gpu_name}) ===")
        loaded = {}
        for num_layers, width in self.configs:
            tag = cfg_tag(num_layers, width)
            m = self.load_drafter(num_layers, width)
            gb = (sum(p.numel() for p in m.parameters()) + self.HEAD.numel()) * 2 / 1e9
            print(f"  {tag:10}: {gb:.2f} GB bf16 weights read per pass")
            loaded[(num_layers, width)] = m

        header = f"{'cache':>6}{'new':>5}" + "".join(f"{cfg_tag(l, w) + ' ms':>13}" for l, w in self.configs)
        print(header)

        timing_rows = []
        for context in [256, 1024]:
            for new in [1, self.args.k + 1]:
                feats = torch.randn(context + new, self.D, device=self.dev, dtype=torch.bfloat16)
                toks = torch.randint(0, self.target.config.vocab_size, (context + new,), device=self.dev)
                ms_list = []
                for num_layers, width in self.configs:
                    m = loaded[(num_layers, width)]
                    cache = new_cache(m)
                    draft_step(m, cache, feats[:context], toks[:context], self.args.k, self.D2T)

                    for _ in range(10):
                        draft_step(m, cache, feats[context:], toks[context:], self.args.k, self.D2T)
                        crop_cache(cache, context)

                    if self.dev == "cuda":
                        events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                                  for _ in range(repeats)]
                        for s_ev, e_ev in events:
                            s_ev.record()
                            draft_step(m, cache, feats[context:], toks[context:], self.args.k, self.D2T)
                            e_ev.record()
                            crop_cache(cache, context)
                        self.sync()
                        mean_ms = sum(s.elapsed_time(e) for s, e in events) / repeats
                    else:
                        t0 = time.perf_counter()
                        for _ in range(repeats):
                            draft_step(m, cache, feats[context:], toks[context:], self.args.k, self.D2T)
                            crop_cache(cache, context)
                        mean_ms = 1000.0 * (time.perf_counter() - t0) / repeats

                    ms_list.append(mean_ms)
                    timing_rows.append({
                        "cache": context, "new": new, "layers": num_layers, "width": width, "ms": mean_ms
                    })
                print(f"{context:6}{new:5}" + "".join(f"{t:13.2f}" for t in ms_list))

        for m in loaded.values():
            del m
        torch.cuda.empty_cache()
        json.dump(timing_rows, open(os.path.join(self.out_dir, "draft_timing.json"), "w"), indent=2)
        return timing_rows


def main():
    args = parse_args()
    exp = FairPlayExperiment(args)
    exp.prepare_data_and_vocab()

    if args.mode in ("train", "all"):
        exp.train_all()

    if args.mode in ("check", "all"):
        exp.run_checks()

    if args.mode in ("eval", "all"):
        if args.manifest and os.path.exists(args.manifest):
            prompts = exp.load_prompts("manifest", exp.n_eval)
            exp.run_fair_play_eval(prompts, task_name="manifest_30")
        else:
            prompts = exp.load_prompts("MT-Bench", exp.n_eval)
            exp.run_fair_play_eval(prompts, task_name="MT-Bench")

    if args.mode in ("validate", "all"):
        for task in ["MT-Bench", "HumanEval", "GSM8K"]:
            prompts = exp.load_prompts(task, exp.n_task)
            exp.run_fair_play_eval(prompts, task_name=task)
        exp.benchmark_drafter_alone()


if __name__ == "__main__":
    main()
