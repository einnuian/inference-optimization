"""Capture native scheduler decisions in a separate synchronous P-EAGLE diagnostic process."""
import json
import os
from vllm.v1.core.sched.scheduler import Scheduler


class DevelopmentScheduler(Scheduler):
    def update_from_output(self, scheduler_output, model_runner_output):
        events = []
        for rid in scheduler_output.num_scheduled_tokens:
            request = self.requests.get(rid)
            if request is None or request.is_finished():
                continue
            idx = model_runner_output.req_id_to_index[rid]
            sampled = model_runner_output.sampled_token_ids
            tokens = list(sampled[idx]) if sampled else []
            if not tokens:
                continue
            submitted = scheduler_output.scheduled_spec_decode_tokens.get(rid)
            invalid = (scheduler_output.num_invalid_spec_tokens or {}).get(rid, 0)
            if self.num_sampled_tokens_per_step != 1 or request.async_tokens_to_discard:
                raise RuntimeError("Unexpected sampling or asynchronous discard mode")
            event = {"request_id":rid,"submitted":len(submitted)-invalid if submitted else None,
                     "accepted_before_stop":len(tokens)-1 if submitted else 0,"tokens":tokens}
            events.append(event)
        result = super().update_from_output(scheduler_output, model_runner_output)
        if events:
            with open(os.environ["HPML_DEV_SCHEDULER_TRACE"],"a") as dst:
                for item in events:
                    dst.write(json.dumps(item)+"\n")
        return result
