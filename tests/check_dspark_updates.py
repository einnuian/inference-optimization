"""Preflight the external DSpark sampler, BF16 objective and checkpoint on a tiny network."""

from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from check_overlap_reference import reference
from test_compact import TOY, Frozen
from training.reuse import dspark_updates as recipe
from training.reuse.overlap import OverlapDraft, backward_turn
from training.reuse.train import persist, restore_or_start


def check(repo, device):
    torch.set_num_threads(1)
    sampler, factory = recipe.components(repo)
    torch.manual_seed(35)
    target = Frozen().to(device).bfloat16()
    model = OverlapDraft(TOY).to(device).bfloat16()
    opt = recipe.optimizer(factory, model)

    def row(n):
        return dict(
            prompt_ids=[4, 2, 6],
            completion_ids=[i % 17 for i in range(n)],
            assistant_loss_mask=[0] * 3 + [1] * n,
        )

    for n in (2, 7, 513, 973):
        data = row(n)
        for cursor in (0, 18431, 18432, 184319):
            positions = recipe.sample(sampler, data, cursor, device)
            epoch, offset = divmod(cursor, 18432)
            torch.manual_seed(42 + epoch * 18618 + offset)
            anchors, keep = sampler(
                seq_len=3 + n,
                loss_mask=torch.tensor([data["assistant_loss_mask"]], device=device),
                num_anchors=512,
                device=device,
            )
            assert [j + 2 for j in positions] == anchors[0, keep[0]].tolist()

    # Probe both a tail window and a long example that crosses the 64-start readout chunk.
    errors = []
    for n in (2, 83, 973):
        data = row(n)
        cuts = recipe.sample(sampler, data, 18432, device)
        model.zero_grad(set_to_none=True)
        ref = deepcopy(model)
        loss = reference(ref, target, data, cuts, 512, device)
        actual = backward_turn(model, target, data, cuts, 512)[0]

        def grad(net):
            return torch.cat([p.grad.flatten().float() for p in net.parameters()])

        x, y = grad(model), grad(ref)
        relative = float((x - y).norm() / y.norm())
        errors.append((float((loss - actual).abs()), relative))
        # BF16 sums chunk gradients in a different order. Check both loss and gradient norm.
        torch.testing.assert_close(actual, loss, atol=1e-5, rtol=1e-4)
        if not relative < 0.025:
            raise ValueError(f"BF16 gradient mismatch at length {n}: {relative}")

    def step(model, opt, j):
        model.zero_grad(set_to_none=True)
        data = row(93 + j)
        positions = recipe.sample(sampler, data, j, device)
        backward_turn(model, target, data, positions, 512)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()

    sig = recipe.signature()
    for j in range(16):
        step(model, opt, j)
    with TemporaryDirectory() as tmp:
        where = Path(tmp)
        progress = dict(step=16, best=None)
        persist(where / "last.pt", sig, progress, model, opt)
        other = OverlapDraft(TOY).to(device).bfloat16()
        second = recipe.optimizer(factory, other)
        assert restore_or_start(where, other, second, sig) == progress
        for j in (16, 17, 18):
            if opt.get_learning_rate() != second.get_learning_rate():
                raise ValueError("Scheduler diverged after resume")
            step(model, opt, j)
            step(other, second, j)
        torch.testing.assert_close(model.state_dict(), other.state_dict(), rtol=0, atol=0)
        torch.testing.assert_close(opt.fp32_params, second.fp32_params, rtol=0, atol=0)
        torch.testing.assert_close(
            opt.optimizer.state_dict(), second.optimizer.state_dict(), rtol=0, atol=0
        )
    print("REFERENCE", device, "16 anchor checks, 3 comparisons, 3 resumed updates", errors)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    check(**vars(parser.parse_args()))
