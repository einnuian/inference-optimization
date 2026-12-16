"""Exercise the complete file protocol on CPU using independently checked fake logits."""
from contextlib import redirect_stdout
from functools import partial
from io import StringIO
from pathlib import Path
import tempfile
import time
from unittest import TestCase
from unittest.mock import patch

import torch

from test_packet_decode import Chain, system
from test_queue_decode import Flexible
from training.reuse.artifacts import read
from training.reuse.queue_decode import run
from training.reuse.queue_panel import clocks, records
from training.reuse.queue_plan import EVALUATION, select
from training.reuse.queue_results import reconcile
from training.reuse.queue_system import calibrate, evaluate, warmup


class TestPanel(TestCase):
    def test_capture_and_rebuild(self):
        engine,_ = system()
        engine.capacity = 320
        inputs = [[i,i%12+19] for i in range(32)]
        prompts = [torch.tensor([seq]) for seq in inputs]
        data = dict(inputs=inputs,cap=45,eos=[32])
        drafts = dict(serial=[None]*4,tree=[Flexible() for _ in range(4)],
                      chain=[Chain(31) for _ in range(4)])
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()), \
                patch("training.reuse.queue_system.run",partial(run,sync=lambda:None)), \
                patch("torch.cuda.synchronize",lambda:None):
            dest = Path(tmp)
            warmup(engine,drafts,prompts[:4],{32})
            info = dict(begin_ns=time.monotonic_ns())
            selected,clock = calibrate(dest,engine,data,prompts,drafts,{32})
            info.update(calibration=clock,trial_ns=time.monotonic_ns())
            evaluate(dest,engine,data,prompts,drafts,{32},selected)
            info.update(trial_end_ns=time.monotonic_ns())
            self.assertGreater(clocks(info,selected),0)
            self.assertEqual(selected,read(dest/"selection.json"))
            self.assertEqual(selected,select(data,list(records(dest/"reference.jsonl")),
                                             records(dest/"probes.jsonl")))
            truth = reconcile(data,selected["policies"],records(dest/"single.jsonl"),
                              records(dest/"timing.jsonl"),records(dest/"paths.jsonl"))
            self.assertEqual(truth,[list(range(inputs[i][-1]+1,33)) for i in EVALUATION])
            with self.assertRaises(ValueError):
                clocks(dict(info,trial_ns=clock["end_ns"]-1),selected)
