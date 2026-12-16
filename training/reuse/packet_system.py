"""Register the development controls and give each request its own draft state."""
from __future__ import annotations

from pathlib import Path

from .artifacts import digest
from .diagnostic import read_compact
from .graphdraft import GraphDraft, GraphTree
from .history_benchmark import methods_for
from .math_panel import CAP
from .native_panel import requests
from .packet_layout import CAPACITY, LAYOUTS, shapes
from .paired_qwen import PairedQwen
from .peers import resolve_peer
from .rivals import load_rival
from .verified_arms import FIXED, TREE, location

COMPACT = "matched-4608"
SERIAL = "target/serial"
DEEP = "graph-tree-best31-d31-first31-flex-shared"
METHODS = {
    SERIAL: (1, False),
    "dspine/graph-15": (16, False),
    "dspine/graph-31": (32, False),
    "dspine/"+DEEP: (32, True),
    "xpress/graph-512": (16, False),
    COMPACT+"/graph-7": (8, False),
    COMPACT+"/"+TREE: (32, True),
}
USED = tuple(s for s in LAYOUTS if s in METHODS.values())


def register(args):
    """Keep one question per length quartile in each development group."""
    count = getattr(args, "count", 4)
    if count not in (4, 24):
        raise ValueError("Use the first quartet or six separate development quartets")
    data = requests(args.root, args.study, count, "dspine-depth", mirrored=True)
    path, name, expected = location(args, COMPACT)
    actual, compact, sha = read_compact(path)
    if ((name, expected) != (actual, sha) or sha != FIXED[4608] or compact.c.slots != 7
            or data["labels"] != list(map(str, range(4) if count == 4 else range(8, 32))) or data["cap"] != CAP
            or max(map(len, data["warm"] + data["inputs"])) + CAP + 63 > CAPACITY):
        raise ValueError("Changed development conditions")
    xpress, _, revision = resolve_peer(args.root, "xpress")
    data["paths"]["xpress"] = str(xpress)
    weights = dict(dspine=Path(data["paths"]["dspine"]).name, xpress=revision)
    weights[COMPACT] = sha
    data.pop("mirrored")
    data.update(profile="development-groups", weights=weights, capacity=CAPACITY,
                methods=list(METHODS), layouts={k: list(v) for k, v in METHODS.items()})
    print("INPUTS", digest(data), data["weights"], flush=True)
    return data, compact


def make_engine(net):
    engine = PairedQwen(net, CAPACITY, fixed=True, owners=4, row_limit=128)
    for bank in engine.banks:
        bank.uniform_norm = bank.uniform_silu = True
    for layout in USED:
        for blocks in shapes(engine, *layout):
            engine.capture(blocks)
        print("VERIFIER", layout, len(engine.graphs), flush=True)
    if len(engine.graphs) != 15*len(USED):
        raise ValueError("Uncovered group shape")
    return engine


def prepare(root, data, engine, compact):
    """The policies share frozen weights. Every graph owns a private writable history."""
    net = engine.target
    drafts = {SERIAL: [None]*4}
    for key in ("dspine", "xpress"):
        parts, revision = load_rival(root, key, net)
        if revision != data["weights"][key]:
            raise ValueError("Changed released weights")
        for name, (_, tree) in METHODS.items():
            family, policy = name.split("/")
            if family != key:
                continue
            cls = GraphTree if tree else GraphDraft
            drafts[name] = [cls(parts, key, policy, net, CAPACITY) for _ in engine.banks]
            for draft in drafts[name]:
                draft.capture()
            print("DRAFTER", name, flush=True)
    compact = compact.cuda()
    for bank in engine.banks:
        group = methods_for(compact, bank, net, capture=True, policies=("graph-7", TREE))
        for (_, policy), (_, draft) in group.items():
            drafts.setdefault(COMPACT+"/"+policy, []).append(draft)
    if list(drafts) != data["methods"] or any(len(ds) != 4 for ds in drafts.values()):
        raise ValueError("Incomplete set of controls")
    return drafts
