import copy
from dataclasses import replace
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from test_reserve_b import small, Target
from training.refresh_warmup import distill_turn
from training.reserve_b import PrefixHead, ReserveB, draw
from training.reserve_rollout import train_cycle
from training.reserve_teacher import QwenBranchTeacher


def original_full_head(head, rows, forced, mode, eos):
    z = head.project(rows)
    F.linear(z, head.table.weight)
    state = rows.new_zeros(head.c.summary)
    previous = 1
    ids, logits = [], []
    generator = torch.Generator().manual_seed(46)
    for j in range(len(rows)):
        token = head.table.weight[previous, :head.c.summary]
        state = (head.recurrent(state) + head.previous(token)).tanh()
        scores = F.linear(z[j] + head.full(state), head.table.weight).float()
        ids.append(draw(scores, mode, generator) if forced is None else forced[j])
        logits.append(scores)
        previous = ids[-1]
        if previous in eos:
            break
    return torch.tensor(ids), torch.stack(logits)


class FullHeadTests(unittest.TestCase):
    def test_outputs_gradients_sampling_and_projection_row_counts(self):
        torch.manual_seed(4)
        cfg = replace(small(),full_head=True)
        for mode, forced, eos in (("greedy",None,()), ("stochastic",None,()), ("greedy",None,range(cfg.vocab)),
                                  (None,[1,2,3,4,5,6,7],())):
            oracle = PrefixHead(cfg)
            current = copy.deepcopy(oracle)
            old_rows = torch.randn(7,cfg.width,requires_grad=True)
            rows = old_rows.detach().clone().requires_grad_(True)
            ref_ids, ref_scores = original_full_head(oracle,old_rows,forced,mode,eos)
            observed = []
            linear = F.linear
            def track(value, weight, bias=None):
                if weight is current.table.weight:
                    observed.append(value.shape)
                return linear(value,weight,bias)
            with patch.object(F,"linear",side_effect=track):
                if forced is None:
                    ids, scores = current.propose(rows,1,mode,torch.Generator().manual_seed(46),eos)
                else:
                    scores = current.forced_logits(rows,1,forced)
                    ids = torch.tensor(forced)
            self.assertEqual(observed, [torch.Size([cfg.rank])] * len(ids))
            self.assertTrue(torch.equal(ref_ids,ids) and torch.equal(ref_scores,scores))
            ref_scores.square().sum().backward()
            scores.square().sum().backward()
            self.assertTrue(torch.equal(old_rows.grad,rows.grad))
            for old, new in zip(oracle.parameters(),current.parameters()):
                self.assertTrue(torch.equal(old.grad,new.grad))

    def test_actual_warmup_and_joint_counters_for_both_heads(self):
        for full in (False, True):
            torch.manual_seed(17)
            cfg = replace(small(),full_head=full)
            model = ReserveB(cfg)
            teacher = QwenBranchTeacher(Target(cfg),cfg)
            row = {"id":"a","prompt_ids":[1,2,3],"completion_ids":[4,5,6,7,8,9,10]}
            _, warm, _ = distill_turn(model,teacher,row,seed=42,cursor=0,anchors=3,temperature=1.,eos=[],stop=[False])
            cycle = train_cycle(model,teacher,row["prompt_ids"],generator=torch.Generator().manual_seed(3),
                                eos=range(cfg.vocab),mode="greedy",phase="joint",max_new_tokens=7)
            for work, width, base_rows in ((warm,warm["supervised_prediction_rows"],warm["supervised_prediction_rows"]),
                                           (cycle.work,1,7)):
                self.assertEqual(work["base_draft_logit_rows"],0 if full else base_rows)
                self.assertEqual(work["full_correction_vocab_rows"],width if full else 0)
                self.assertEqual(work["shortlist_correction_rows"],0 if full else width)
