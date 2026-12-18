"""Compare the frozen-reply evaluation against the original grid and deployment path."""
from types import SimpleNamespace as NS
from unittest import TestCase

import torch

from test_committed_grid import toy
from training.reuse.committed_grid import FrozenReadout, table
from training.reuse.extension import visits
from training.reuse.recovery_validation import SEARCH, advances, measure, runner
from training.reuse.recovery_value import boundaries


class TestRecoveryValidation(TestCase):
    def setup_runner(self):
        net = toy()
        target = FrozenReadout.__new__(FrozenReadout)
        target.embed,target.head = net.embed,net.head
        return net,runner(net.model,target)

    def test_grids_and_packed_paths(self):
        net,draft = self.setup_runner()
        for base in (1,4):
            x = torch.randn(4,base+10,16)
            y = [10,14,17,8,1,32,17,6,25,8,3]
            data,checks = table(net,base,x,y)
            rec = NS(table=data,limits=dict(original=checks["direct_calls"]))
            draft.graph = None
            result = measure(draft,base,x,y)
            self.assertEqual(tuple(result),SEARCH)
            for n in (15,31):
                self.assertEqual(result["tree"+str(n)],[e.step for e in boundaries(rec,n)])
            self.assertEqual(len(visits(result["tree31"])),checks["direct_calls"])
            draft.graph = NS(replay=draft.forward)
            self.assertEqual(measure(draft,base,x,y),result)
            changed = x.clone()
            changed[-1] += 20.
            self.assertEqual(measure(draft,base,changed,y),result)

    def test_exact_chain_and_exits(self):
        choices = torch.arange(16).expand(10,7,16)
        scores = torch.zeros(10,7,16,16)
        data = advances(choices,scores,[0]*11)
        self.assertEqual(data["chain"],[8,8,8,7,6,5,4,3,2,1])
        self.assertTrue(all(z[-1]==1 for z in data.values()))
        with self.assertRaises(ValueError):
            advances(choices,scores,[0]*10)
        with self.assertRaises(ValueError):
            advances(choices,scores+float("nan"),[0]*11)
        with self.assertRaises(ValueError):
            advances(choices*0,scores,[0]*11)
