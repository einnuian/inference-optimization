"""Compare two draft projections on Golem's 31-position DSpine tree."""

from .graphdraft import GraphTree
from .narrow import ranked_columns
from .packed_head import PackedHead
from .packet_layout import CAPACITY
from .packet_system import DEEP
from .readout_order import WIDTH as ROWS


def build_pack(weight, order):
    """Pack the first 32,768 rows from the verified training frequency order."""
    if order.device.type != "cpu":
        raise ValueError("Supply the CPU training order from training_ids")
    return PackedHead(weight, order.to(weight.device), ROWS, "fixed")


def project(draft, hidden):
    """Keep the full Qwen call in its original batch-one shape."""
    if draft.pack is None:
        return draft.head(hidden[None])[0]
    return draft.pack.project(hidden)


def shortlist(draft, scores):
    """Preserve Proposal.select on the control and resolve packed ties by global ID."""
    if draft.pack is None:
        if scores.is_cuda:
            return draft.refiner.base.kernels.topk_ids(scores, 16)
        return scores.argsort(dim=-1, descending=True, stable=True)[:, :16].sort(-1).values
    ids = draft.pack.ids
    return ids[ranked_columns(scores, ids)].sort(-1).values


class ReadoutGraph(GraphTree):
    """Retain the exact tensors that feed the captured tree for qualification."""

    def forward(self):
        hidden, stash = self.hidden()
        self.last_hidden = hidden[0, 1:]
        self.last_scores = project(self, self.last_hidden)
        self.last_candidates = shortlist(self, self.last_scores)
        return self.refiner.select_candidates(self.last_candidates, stash, self.noise)


def make_drafts(parts, net, pack, owners=4):
    """Each owner and arm gets a private cache and tree before capture."""
    head = net.get_output_embeddings()
    if (type(owners) is not int or not 1 <= owners <= 4 or head.bias is not None
            or head.training or head.weight.requires_grad or parts[1].head is not head.weight
            or pack.weight is not head.weight or pack.rule != "fixed" or not pack.ready
            or len(pack.ids) != ROWS):
        raise ValueError("Use a fixed training pack and the shared frozen Qwen head for 1–4 owners")

    def arm(projection):
        drafts = [ReadoutGraph(parts, "dspine", DEEP, net, CAPACITY) for _ in range(owners)]
        for draft in drafts:
            draft.pack = projection
        return drafts

    return arm(None), arm(pack)
