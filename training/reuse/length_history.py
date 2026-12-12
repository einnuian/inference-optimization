"""Estimate draft lengths from finished rounds of the current answer.

The training fold uses only the other nine answers. All lengths truncate one
set of 15 predictions. Prices are hypothetical and omit decision overhead.
"""

from pathlib import Path
import sys

from .length_routes import DEPTHS, read_paths, routes, table, walk

# The prefill supplies one token of the 128-token limit.
LIMIT = 127


def learn(training):
    """Pool continuation counts with one half of a success and failure per slot."""
    successes = [0.5] * 15
    exposed = [1] * 15
    for advances in training:
        for i in walk(advances):
            # At the end of a trace the last observed token might be a
            # correction, a bonus or a match. Leave its status unobserved.
            last = min(advances[i], 15, len(advances) - i - 1)
            for j in range(1, last + 1):
                successes[j - 1] += int(advances[i] > j)
                exposed[j - 1] += 1
    return [s / n for s, n in zip(successes, exposed)]


class History:
    """Only a verified round can update the estimated acceptance probabilities."""

    def __init__(self, prior, weight):
        if len(prior) != 15 or not all(0 <= x <= 1 for x in prior) or weight <= 0:
            raise ValueError("Invalid probabilities or prior weight")
        self.hits = [x * weight for x in prior]
        self.seen = [weight] * 15

    def add(self, depth, advance):
        if depth not in DEPTHS or not 1 <= advance <= depth + 1:
            raise ValueError("Impossible advance")
        # A bonus after a run of d matches reveals nothing about slot d+1.
        for j in range(1, min(advance, depth) + 1):
            self.seen[j - 1] += 1
            self.hits[j - 1] += int(advance > j)

    def choose(self, room, cost):
        if not 1 <= room <= LIMIT:
            raise ValueError("No available output position")
        reach = expected = 1.0
        scores = {}
        for j in range(1, 16):
            if j < room:
                reach *= self.hits[j - 1] / self.seen[j - 1]
                expected += reach
            if j in DEPTHS:
                scores[j] = expected / cost[j]
        return max(scores, key=scores.get)


def simulate(advances, cost, history=None, depth=None):
    """Account for the known output limit. EOS is observed only on arrival."""
    if not 1 <= len(advances) <= LIMIT or not (
        (history is None and depth in DEPTHS) or (history is not None and depth is None)
    ):
        raise ValueError("Need a valid trace and exactly one policy")
    i = paid = 0
    while i < len(advances):
        room = LIMIT - i
        if history is None:
            d = min(k for k in DEPTHS if k == depth or k + 1 >= room)
        else:
            d = history.choose(room, cost)
        n = min(advances[i], d + 1)
        if not 1 <= n <= len(advances) - i:
            raise ValueError("Invalid observed advance")
        i += n
        paid += cost[d]
        if history is not None and i < len(advances):
            history.add(d, n)
    return paid


def sensitivity(paths):
    paths = list(paths)
    if len(paths) < 2 or len({k for k, _, _ in paths}) != len(paths):
        raise ValueError("Require distinct prompts")
    for _, a, c in paths:
        routes(a, c)
    priors = {k: learn(z for j, _, z in paths if j != k) for k, _, _ in paths}
    for extra in (0, 1, 2, 3, 4, 5, 6, 8, 10):
        cost = {d: 100 + extra * j for j, d in enumerate(DEPTHS)}
        controls = {d: [simulate(c, cost, depth=d) for _, _, c in paths] for d in DEPTHS}
        best = min(controls, key=lambda d: sum(controls[d]))
        ref = controls[best]
        for weight in (1, 2, 4, 8, 16):
            paid = [simulate(c, cost, History(priors[k], weight)) for k, _, c in paths]
            yield dict(
                extra_pct=extra,
                prior_weight=weight,
                control=best,
                baseline=sum(ref),
                history=sum(paid),
                saving_pct=round(100 * (1 - sum(paid) / sum(ref)), 6),
                wins=sum(p < r for p, r in zip(paid, ref)),
                losses=sum(p > r for p, r in zip(paid, ref)),
            )


if __name__ == "__main__":
    print(table(sensitivity(read_paths(Path(sys.argv[1]) / "advances-14370998.csv"))), end="")
