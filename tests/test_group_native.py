"""Reject reordered native results and keep unavailable clocks explicit."""
from types import SimpleNamespace
from unittest import TestCase, mock

from training.reuse import group_native as g
from training.reuse.artifacts import digest
from training.reuse.packet_records import record
from training.reuse.packet_cost import validate_native


def fake_engine(input_ids, rid, sampling_params):
    single = isinstance(rid, str)
    prompts = [input_ids] if single else input_ids
    ids = [rid] if single else rid
    out = [dict(output_ids=[x[0], 99], meta_info=dict(id=n, prompt_tokens=len(x), completion_tokens=2,
                                                      spec_verify_ct=1, spec_num_correct_drafts=0,
                                                      spec_num_proposed_drafts=15, e2e_latency=.2))
           for x, n in zip(prompts, ids, strict=True)]
    return out[0] if single else out


def output(x, name):
    a = dict(inputs=digest(x), seconds=1., ids=[[q[0], 99] for q in x],
             internal_first=[None]*len(x), internal_elapsed=[None]*len(x))
    width = g.WIDTH[name]
    if name.startswith("vllm/"):
        a["usage"] = [dict(num_drafts=int(bool(width)), num_draft_tokens=width, num_accepted_tokens=0)]
    else:
        a["usage"] = [dict(rounds=int(bool(width)), proposed=width, accepted=0) for _ in x]
    return a


class Native(TestCase):
    @mock.patch.object(g.torch.cuda, "synchronize")
    def test_rid(self, sync):
        engine = SimpleNamespace(engine=SimpleNamespace(generate=fake_engine), name="dspine")
        for prompts in ([[1]], [[1],[2],[3],[4]]):
            r = g.sglang_call(engine, prompts, [99], 64)
            g.checked("sglang/dspine", prompts, r, [99], 64)
            self.assertEqual(r["ids"][0], [1, 99])
            self.assertEqual(r["internal_first"], [None]*len(prompts))
        engine.engine.generate = lambda **kw: fake_engine(**kw)[::-1]
        with self.assertRaises(ValueError):
            g.sglang_call(engine, prompts, [99], 64)

    @mock.patch.object(g.torch.cuda, "synchronize")
    def test_vllm(self, sync):
        def generate(inputs, params, use_tqdm):
            return [SimpleNamespace(request_id=str(i), finished=True, prompt_token_ids=x["prompt_token_ids"],
                        outputs=[SimpleNamespace(token_ids=[11, 99])], metrics=SimpleNamespace(first_token_latency=.2))
                    for i, x in enumerate(inputs)]
        llm = SimpleNamespace(generate=generate)
        engine = SimpleNamespace(width=7, engine=llm)
        prompts = [[1], [2], [3], [4]]
        count = output(prompts, "vllm/dspark")["usage"][0]
        before = dict.fromkeys(count, 0)
        with mock.patch.dict("sys.modules", {"vllm": SimpleNamespace(SamplingParams=SimpleNamespace)}), \
                mock.patch.object(g, "counters", side_effect=[before, count]):
            rec = g.vllm_call(engine, prompts, [99], 64)
        self.assertEqual(rec["internal_first"], [.2]*4)
        g.checked("vllm/dspark", prompts, rec, [99], 64)
        rec["usage"][0]["num_accepted_tokens"] = 8
        with self.assertRaises(ValueError):
            g.checked("vllm/dspark", prompts, rec, [99], 64)

    def test_roundtrip(self):
        data = dict(labels=list("abcd"), inputs=[[i] for i in range(4)], warm=[[8],[7]], eos=[99], cap=4)
        for name in g.NATIVE:
            one = g.order(data, name, 0)
            two = g.order(data, name, 1)
            self.assertEqual([r[2] for r in one], [r[2] for r in two[::-1]])
            checks = [output(x, name) for x in g.warmups(data["warm"])]
            rows = [record(data, key, output([data["inputs"][i] for i in key[2]], name)) for key in one]
            validate_native(data, name, 0, rows, checks)
            with self.assertRaises(ValueError):
                validate_native(data, name, 0, rows[::-1], checks)
            rows[0]["ids"][0] = [4]
            with self.assertRaises(ValueError):
                validate_native(data, name, 0, rows, checks)
