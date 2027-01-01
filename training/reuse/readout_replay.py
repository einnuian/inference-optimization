"""Time isolated CUDA readout graphs on four matched DSpine states."""
import math

import torch

from .artifacts import digest
from .readout_graph import ROWS, project, shortlist

COMPONENTS = ("projection", "shortlist", "combined")
ARMS = ("full", "reduced")
OWNERS, REPEATS, INNER, WARMUP = 4, 8, 8, 3


def _schedule():
    pairs = [(c, a) for c in COMPONENTS for a in ARMS]
    for repeat in range(REPEATS):
        yield from pairs[::-1] if repeat % 2 else pairs


def _receipt(values):
    samples = []
    groups = {c: {a: [] for a in ARMS} for c in COMPONENTS}
    for (component, arm), us in zip(_schedule(), values, strict=True):
        if type(us) is not float or not 0 < us < math.inf:
            raise ValueError("Expected a finite positive CUDA duration")
        samples.append(dict(component=component, arm=arm, us=us))
        groups[component][arm].append(us)
    means = {c: {a: math.fsum(xs)/REPEATS for a, xs in g.items()} for c, g in groups.items()}
    return dict(owners=OWNERS, positions=31, warmup=WARMUP, repeats=REPEATS, inner=INNER,
                matched=True, samples=samples, mean_us=means)


def validate(receipt):
    """Rebuild the mirrored sequence and the means per 31-position call."""
    try:
        expected = _receipt(row["us"] for row in receipt["samples"])
        if digest(expected) != digest(receipt):
            raise ValueError("Changed readout replay protocol or means")
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError("Malformed readout replay timings") from exc


def _outputs(component, drafts, hidden):
    outputs = []
    for d, x in zip(drafts, hidden, strict=True):
        scores = d.last_scores if component == "shortlist" else project(d, x)
        if component != "shortlist":
            outputs.append((scores, d.last_scores))
        if component != "projection":
            outputs.append((shortlist(d, scores), d.last_candidates))
    return outputs


def _check(outputs):
    for actual, expected in outputs:
        if actual.dtype != expected.dtype or not torch.equal(actual, expected):
            raise ArithmeticError("Replay changed captured DSpine scores or candidate IDs")


def _fresh(graph, outputs):
    """Require new writes even when every warm replay uses the same inputs."""
    for actual, expected in outputs:
        if actual.data_ptr() == expected.data_ptr():
            raise ArithmeticError("Isolated replay must own its output buffers")
        actual.fill_(float("nan") if actual.is_floating_point() else -1)
    graph.replay()
    _check(outputs)


def _capture(component, drafts, hidden, stream):
    for _ in range(WARMUP):
        _outputs(component, drafts, hidden)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        outputs = _outputs(component, drafts, hidden)
    for _ in range(WARMUP):
        graph.replay()
    _fresh(graph, outputs)
    return graph, outputs


def _time(graph, start, end):
    graph.replay()
    start.record()
    for _ in range(INNER):
        graph.replay()
    end.record()
    end.synchronize()
    return 1000 * start.elapsed_time(end) / (INNER * OWNERS)


@torch.inference_mode()
def probe(full, reduced):
    """Replay four consecutive single-owner calls and report microseconds per call."""
    if (len(full) != OWNERS or len(reduced) != OWNERS
            or len({id(d) for d in (*full, *reduced)}) != 2 * OWNERS):
        raise ValueError("Expected four owners per arm")
    for f, r in zip(full, reduced, strict=True):
        if (f.graph is None or r.graph is None or f.pack is not None or r.pack is None
                or f.head is not r.head or not f.last_hidden.is_cuda
                or f.last_hidden.shape != (31, 4096) or f.last_hidden.dtype != r.last_hidden.dtype
                or not torch.equal(f.last_hidden, r.last_hidden)
                or f.last_scores.shape != (31, 151936) or r.last_scores.shape != (31, ROWS)):
            raise ValueError("Expected matched, captured DSpine readouts")
    hidden = [d.last_hidden for d in full]
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        graphs = {(c, a): _capture(c, drafts, hidden, stream)
                  for c in COMPONENTS for a, drafts in zip(ARMS, (full, reduced), strict=True)}
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        end.record()
        result = _receipt(_time(graphs[key][0], start, end) for key in _schedule())
        for _, outputs in graphs.values():
            _check(outputs)
    torch.cuda.current_stream().wait_stream(stream)
    return result
