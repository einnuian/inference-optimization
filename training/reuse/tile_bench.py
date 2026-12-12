"""Check common-prefix tiling and measure attention and branch search separately."""
from __future__ import annotations

import argparse
from pathlib import Path
import random
import statistics

import torch

from ..candidate_retention import write_json
from .artifacts import device_info
from .fork import pack
from .frontier import refine
from .order_check import sample_paths, test_attention
from .static import ancestry


def tiles(start, end, capacity):
    """CPU launch model of the shared kernel, one group of key and value heads."""
    if len(end) not in (8, 16, 32) or start != end[0] or not 0 <= start <= capacity-len(end) or capacity % 64:
        raise ValueError("Expected a valid tree at a tile-aligned capacity")
    full = capacity//64
    for task in range(full+8):
        for unit in range(len(end)//4):
            if task < full:
                if task < start//64:
                    for i in range(4):
                        yield unit*4+i, task
            else:
                row = unit*4+(task + 4 - full%4)%4
                tile = start//64+(task-full)//4
                if tile*64 <= end[row]:
                    yield row, tile


def measurement(operations, repetitions=24, inner=20):
    """Compare replay latency on the same buffers. Reverse each randomized block."""
    graphs = {}
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for name, f in operations.items():
            for _ in range(3):
                f()
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                out = f()
            graphs[name] = graph, out
    torch.cuda.current_stream().wait_stream(stream)
    rng = random.Random(35)
    names = list(graphs)
    samples = {k: [] for k in graphs}
    for t in range(repetitions+4):
        if t % 2 == 0:
            rng.shuffle(names)
        for name in (names if t % 2 == 0 else reversed(names)):
            graph, _ = graphs[name]
            begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            graph.replay()
            begin.record()
            for _ in range(inner):
                graph.replay()
            end.record()
            end.synchronize()
            if t >= 4:
                samples[name].append(begin.elapsed_time(end)*1000/inner)
    return dict(microseconds={key: statistics.median(v) for key, v in samples.items()},
                samples=samples, inner=inner)


@torch.inference_mode()
def main():
    from .ordered import chronological
    p = argparse.ArgumentParser()
    p.add_argument("--gpu", required=True, choices=["A6000", "L40", "L40S"])
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    identity = device_info(args.gpu)
    torch.backends.cuda.matmul.allow_tf32 = False
    checks = test_attention(shared=True)
    print("Exact rows", sum(v["exact"] for v in checks), flush=True)
    rng = torch.Generator("cuda").manual_seed(90)
    def rand(h, n):
        return torch.randn((1, h, n, 128), generator=rng, device="cuda", dtype=torch.bfloat16)
    cap = 1536
    q, k, v = rand(32, 16), rand(8, cap), rand(8, cap)
    reports = []
    for start in [48, 63, 128, 253, 512, 999, cap-16]:
        visible, positions, slots = sample_paths(start, 16, "cuda")
        mask = (torch.arange(cap, device="cuda")[None] < start).expand(16, -1).clone()
        mask.index_copy_(1, slots, visible)
        route = ancestry(slots, mask)
        # Every input has a full tree and a second, linear history as a control.
        for layout, pos in (("branched", positions), ("linear", slots)):
            if layout == "linear":
                mask.index_copy_(1, slots, torch.ones_like(visible).tril())
                route = ancestry(slots, mask)
            def routed():
                return chronological(q, k, v, pos, route)
            def shared():
                return chronological(q, k, v, pos, route, shared=True)
            def linear():
                return chronological(q, k, v, slots)
            y = shared()
            if not torch.equal(y, routed()) or (layout == "linear" and not torch.equal(y, linear())):
                raise ValueError("Row mismatch before timing")
            r = measurement(dict(linear=linear, routed=routed, shared=shared))
            print(start, layout, r["microseconds"], flush=True)
            reports.append(dict(start=start, layout=layout, **r))
    table = 3*torch.randn((1, 15, 16, 16), device="cuda", generator=rng)
    searches = measurement(dict(single=lambda: pack(table), double=lambda: pack(table, alternatives=2),
                                repair=lambda: refine(pack(table), table)))
    print("Search", searches["microseconds"], flush=True)
    write_json(args.out/"micro.json", dict(identity=identity, checks=checks,
                                          attention=reports, searches=searches))


if __name__ == "__main__":
    main()
