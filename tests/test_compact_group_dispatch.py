"""Exercise a custom grouped arm through the shared timing and warmup loops."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from test_golem_study import Clock, group
from test_packet_decode import Script, system
from training.reuse import golem_study
from training.reuse.packet_decode import measure


class Dispatch(TestCase):
    def test_custom_arm_uses_group_only_for_treatment(self):
        engine, prompts = system()
        methods = {"serial": (1, False), "control": (32, True), "treatment": (32, True)}
        private = [Script(31) for _ in prompts]
        shared = [Script(31) for _ in prompts]
        drafts = {"serial": [None]*4, "control": private, "treatment": shared}
        data = dict(labels=list("0123"), inputs=[x[0].tolist() for x in prompts], cap=44,
                    methods=list(methods), layouts={k: list(v) for k, v in methods.items()})

        def checked(active):
            for request in active:
                self.assertIs(request.draft, shared[request.owner])
            return group(active)

        calls = Mock(side_effect=checked)
        options = dict(methods=methods, grouped_method="treatment")
        warm = [x[:, -1:] for x in prompts]
        golem_study.warmup(engine, drafts, warm, {32}, calls, **options)
        self.assertTrue(calls.called)
        calls.reset_mock()
        with TemporaryDirectory() as tmp, patch("builtins.print"), patch.object(golem_study, "ReplayClock", Clock), \
                patch.object(golem_study, "measure", side_effect=lambda *a, **k: measure(*a, **k, sync=lambda: None)):
            folder = Path(tmp)
            golem_study.evaluate(folder, engine, data, prompts, drafts, {32}, calls, **options)
            rows = golem_study.read_rows(folder/"timing.jsonl")
            audits = golem_study.read_rows(folder/"paths.jsonl")
        timed = sum(r["calls"] for r in rows if r["method"] == "treatment")
        replayed = sum(max(map(len, r["events"])) for r in audits if r["method"] == "treatment")
        self.assertEqual(calls.call_count, timed+replayed)
