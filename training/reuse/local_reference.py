"""Check the local DSpark and DFlash exports against the pinned DeepSpec evaluator."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from types import SimpleNamespace

import torch

from ..candidate_retention import sha_file, write_json
from .artifacts import digest, resolve, source, target_model
from .cpu_quality import FROZEN
from .decode import Block
from .full_grid import committed, streams
from .graphdraft import GraphDraft
from .matched_calls import STEP, audit, trace
from .math_panel import CAPACITY
from .paired import export
from .pilot import load_model
from .quality_cases import study
from .verified_arms import LOCAL

PANEL = (0, 1, 2, 3)
WEIGHTS = {
    "local-dspark": "2c25ca2a11a49863204fcf591b5310c4b7ac5478dc0bc4e270bbebccf11a65cc",
    "local-dflash": "814ac7f9e52df1a368870e9c4f6493b63bc849a31a44ac274783ed5f454809d8",
    "dspark": "03326e5043815da1f81b109078b2889737c26017",
    "dflash-deepspec": "9e44dbbb6cb68b0c943abf9c5fc3c17c00897cdf",
}


class Reference:
    """Call the authors' context extraction, cache, backbone and token sampler."""
    def __init__(self, model, evaluator, extract):
        self.model = model
        self.api = evaluator.__new__(evaluator)
        self.api.args = SimpleNamespace(temperature=0., confidence_threshold=0.)
        self.api.draft_model = model
        self.extract = extract
        self.positions = torch.arange(CAPACITY)[None]

    def begin(self, tokens, output, positions, prefix_size):
        self.context = self.api._init_context(initial_output=output)
        if self.context.target_hidden_states.size(1) != prefix_size:
            raise ValueError("Reference prefill changed size")

    def collect(self, output, n):
        if n == STEP:
            # The common probe deliberately supplies 16 committed tokens at once.
            features = self.extract(output.hidden_states, self.model.target_layer_ids)
            self.context.target_hidden_states = features
        elif 1 <= n <= 8:
            verified = SimpleNamespace(target_output=output, accepted_draft_tokens=n-1)
            self.api._update(self.context, verified)
        else:
            raise ValueError("Wrong update size")
        if self.context.target_hidden_states.size(1) != n:
            raise ValueError("Incomplete reference features")

    def propose(self, tokens, start):
        cache = self.context.past_key_values_draft
        if cache.get_seq_length()+self.context.target_hidden_states.size(1) != start:
            raise ValueError("Wrong cache position")
        y = self.api._propose(context=self.context, output_ids=tokens,
                              position_ids=self.positions, start=start)
        ids = y.verify_input_ids
        if (cache.get_seq_length() != start or ids.shape != (1, 8) or
                int(ids[0, 0]) != int(tokens[0, start]) or y.draft_token_count != 7):
            raise ValueError("The native function returned a different block format")
        return Block(ids[:, 1:], None), False


def compare(graph, native, answer, fixed):
    """Count differences only where both proposals used the same visible text."""
    a, b = [audit(rows, answer, fixed=fixed) for rows in (graph, native)]
    x, y = [{row["start"]: row for row in items} for items in (graph, native)]
    same = sorted(x.keys() & y.keys())
    if not same or (fixed and (len(same) != len(graph) or len(same) != len(native))):
        raise ValueError("Missing common probes")
    def changed(i):
        return sum(p != q for p, q in zip(x[i]["guesses"], y[i]["guesses"], strict=True))
    return dict(graph_starts=a["rounds"], native_starts=b["rounds"],
                graph_hits=a["hits"], native_hits=b["hits"], common=len(same),
                different_tokens=sum(changed(i) for i in same),
                different_blocks=sum(changed(i) > 0 for i in same),
                different_first=sum(x[i]["guesses"][0] != y[i]["guesses"][0] for i in same),
                different_hits=sum(x[i]["hits"] != y[i]["hits"] for i in same),
                different_advance=sum(x[i]["advance"] != y[i]["advance"] for i in same))


@torch.inference_mode()
def run(args):
    source(args.root)
    from deepspec.eval.dspark.evaluator import Qwen3DSparkEvaluator
    from deepspec.modeling.dspark.common import extract_context_feature
    torch.manual_seed(42)
    data = study(args)
    pairs = streams(data)
    net = target_model(data["paths"]["target"], device="cpu", disable_mmap=True)
    graph, native = {}, {}
    for k, sha in WEIGHTS.items():
        path, actual = resolve(args.root, k)
        if actual != sha:
            raise ValueError("Changed training export or release")
        m = load_model(path, k, device="cpu", disable_mmap=True)
        if tuple(m.target_layer_ids) != (1, 9, 17, 25, 33):
            raise ValueError("The drafters need the same Qwen layers")
        graph[k] = GraphDraft(m, LOCAL.get(k, k), "graph-7", net, capacity=CAPACITY)
        native[k] = Reference(m, Qwen3DSparkEvaluator, extract_context_feature)
        print("READY", k, flush=True)
    args.out.mkdir(parents=True, exist_ok=False)
    rows, manifest = [], {}
    for i in PANEL:
        prompt, answer = pairs[i]
        h, teacher = committed(net, graph, (), prompt, answer)
        traces = {}
        for k in WEIGHTS:
            traces[k] = {}
            for key, fixed in (("route", False), ("common", True)):
                g, n = [trace(d, h, prompt, answer, fixed=fixed) for d in (graph[k], native[k])]
                traces[k][key] = dict(graph=g, native=n)
                results = compare(g, n, answer, fixed)
                rows.append(dict(prompt=i, length=len(answer), model=k, mode=key, **results))
                print("COMPARE", i, k, key, results, flush=True)
        path = args.out/f"{i:02}.json"
        write_json(path, traces)
        manifest[i] = dict(sha256=sha_file(path), teacher=teacher, answer=digest(answer), prompt=digest(prompt))
    path = args.out/"comparison.csv"
    path.write_text(export(rows))
    write_json(args.out/"complete.json", dict(teacher_study=FROZEN, release=os.environ["REUSE_COMMIT"],
               job=os.environ["SLURM_JOB_ID"], cpu=torch.backends.cpu.get_cpu_capability(),
               threads=torch.get_num_threads(), torch=str(torch.__version__), weights=WEIGHTS,
               files=manifest, sha256=sha_file(path)))


def main():
    p = argparse.ArgumentParser()
    for key in ("root", "reference", "study", "out"):
        p.add_argument("--"+key, required=True, type=Path)
    run(p.parse_args())


if __name__ == "__main__":
    main()
