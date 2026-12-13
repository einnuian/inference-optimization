"""Check shared first passes, causal list freezing, and independent traversal."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import torch

from training.reuse import forecast_replay as fr
from training.reuse import vocabulary


class ReplayTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)
        self.old = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, self.old)
        self.bridge = SimpleNamespace(write_layer=None, norm=torch.ones(7), head=torch.randn(80, 7),
                                      tg=torch.randn(80, 4), tsv=torch.randn(80, 8), bias=torch.randn(4))
        self.reader = fr.FrozenReader(self.bridge, torch.arange(80), torch.tensor([78, 69]),
                                      options=dict(sizes=(24,), reserve=6, context=4))

    def step(self, reader, anchor, depth=15):
        stash = (torch.randn(depth+1, 7), torch.ones(depth+1), torch.randn(depth+1, 12))
        ids = torch.tensor([[anchor]+[0]*depth])
        scores = torch.randn(depth, 80)
        full = reader.select(scores, stash, ids)
        baseline = fr.TableReader(self.bridge)
        self.assertTrue(torch.equal(full, baseline.select(scores, stash, ids)))
        return scores

    def test_first_full_pass_and_fixed_rows(self):
        answer = [69, 70, 5, 6, 4, 40, 2]
        self.step(self.reader, answer[0])
        frozen = {k: x.clone() for k, x in self.reader.lists.items()}
        for anchor in answer[1:-1]:
            last = self.step(self.reader, anchor)
        output = list(fr.records(self.reader, answer, 1, "prompt", 15))
        self.assertEqual(len(output), 18)
        for key, ids in frozen.items():
            self.assertTrue(torch.equal(ids, self.reader.lists[key]))
            c = self.reader.frames[key][-1][0]
            self.assertTrue(torch.equal(c, ids[vocabulary.top16(last[:, ids])]))
        for counts, row in output:
            frames = self.reader.frames[row["vocabulary"], row["size"]]
            if row["vocabulary"] not in ("fixed", "full"):
                self.assertEqual(row["advances"][0], next(r["advances"][0] for _, r in output
                                 if r["vocabulary"] == "full" and r["search"] == row["search"]))
                self.assertNotIn(0, row["unavailable"])
                self.assertEqual(counts["full_calls"], 1)
            if row["search"] == "best":
                continue
            grid = fr.Grid(*(torch.stack(x) for x in zip(*frames)))
            earlier = vocabulary.summarize(grid, answer, None)
            self.assertEqual(row["calls"], earlier["tree31" if row["search"] == "restricted" else "chain"])

    def test_last_position_can_be_a_correction(self):
        self.step(self.reader, 69, 23)
        for _, line in fr.records(self.reader, [69, 10], 1, "prompt", 23):
            self.assertEqual(line["advances"], [1])
            self.assertEqual(line["calls"], 1)

    def test_no_following_answer_token_until_list_freezes(self):
        seen = []
        finished = []

        def net(input_ids, **kwargs):
            seen.append(input_ids[0].tolist())
            if len(seen) > 1:
                self.assertTrue(finished)
            return SimpleNamespace(hidden_states=(None, torch.randn(1, input_ids.size(1), 2)),
                                   past_key_values="cached")

        def make(model, key, mode, net, *, replay_depth):
            def predict(tokens, start, state, cache, pos):
                self.assertEqual(tokens.size(1), start+1)
                self.assertEqual(state.size(1), start-cache.get_seq_length())
                cache.length = start
                finished.append(tokens[0].tolist())
            return SimpleNamespace(predict=predict)

        class FakeCache:
            length = 0
            def get_seq_length(self):
                return self.length

        with patch.object(fr, "RivalDraft", new=make), patch.object(fr, "records", return_value=[]), \
                patch("transformers.DynamicCache", new=FakeCache):
            list(fr.replay(SimpleNamespace(model=net), (SimpleNamespace(target_layer_ids=[0]), self.bridge),
                           [18, 3], [17, 8, 9, 2], torch.arange(80), 1, "prompt", 23))
        self.assertEqual(seen, [[18, 3], [17, 8]])
        self.assertEqual(finished, [[18, 3, 17], [18, 3, 17, 8], [18, 3, 17, 8, 9]])
        with self.assertRaises(ValueError):
            self.step(self.reader, 1)
