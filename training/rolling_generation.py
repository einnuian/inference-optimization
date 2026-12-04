"""Regenerate indexed conversations with a bounded pool of independent teacher requests."""

from collections import deque

from . import regenerate_turns as original


class RollingTeacher(original.VllmTeacher):
    """Keep the frozen teacher configuration and admit requests between engine steps."""

    def submit(self, request_id, request):
        from vllm.sampling_params import RequestOutputKind

        sampling = {key: original.POLICY[key] for key in (
            "temperature", "top_p", "top_k", "min_p", "repetition_penalty",
            "presence_penalty", "frequency_penalty",
        )}
        params = self.params(**sampling, seed=request["seed"], max_tokens=request["cap"],
                             stop_token_ids=self.stop_ids, output_kind=RequestOutputKind.FINAL_ONLY)
        prompt = {"type": "token", "prompt_token_ids": request["ids"]}
        # vLLM returns a randomized internal ID here. step() returns the supplied ID.
        self.llm.llm_engine.add_request(request_id, prompt, params)

    def step(self):
        for response in self.llm.llm_engine.step():
            if not response.finished or len(response.outputs) != 1:
                raise ValueError("Expected one final completion per external request.")
            answer = response.outputs[0]
            yield response.request_id, (list(response.prompt_token_ids), list(answer.token_ids),
                                        answer.finish_reason, answer.stop_reason)

    def abort(self, request_ids):
        self.llm.llm_engine.abort_request(request_ids)


def check_stop(answer, reason, stop, cap, stop_ids, primary_eos):
    if not answer or len(answer) > cap or any(token in stop_ids for token in answer[:-1]):
        raise ValueError("Invalid completion length or embedded stop token.")
    if reason == "stop":
        expected = None if answer[-1] == primary_eos else answer[-1]
        valid = answer[-1] in stop_ids and stop == expected and type(stop) is type(expected)
    else:
        valid = reason == "length" and len(answer) == cap and answer[-1] not in stop_ids and stop is None
    if not valid:
        raise ValueError("Completion does not match its terminal token, cap and finish reason.")


def save_result(db, request, output, teacher, revision):
    ids, answer, reason, stop = output
    if ids != request["ids"]:
        raise ValueError("The teacher returned different prompt IDs.")
    check_stop(answer, reason, stop, request["cap"], teacher.stop_ids, teacher.tokenizer.eos_token_id)
    row, pos = request["row"], request["pos"]
    result = {key: row[key] for key in ("conversation_id", "group_id", "source", "split")}
    result.update(id=f"{row['conversation_id']}/assistant/{pos}", turn_index=pos,
                  conversation_index=request["idx"], seed=request["seed"],
                  prompt_ids=ids, completion_ids=answer, assistant_loss_mask=[0] * len(ids) + [1] * len(answer),
                  target_revision=revision, tokenizer_revision=revision, finish_reason=reason, stop_reason=stop,
                  generation_config={**original.POLICY, "max_tokens": request["cap"], "stop_token_ids": teacher.stop_ids})
    original.save(db, request["idx"], pos, "generated", result)


def run_rolling(db, indexed_rows, teacher, revision, width, stopping):
    """Use original corpus indices. The caller verifies split, cohort and state identity."""
    if width < 1:
        raise ValueError("A request pool requires a positive width.")
    source = iter(indexed_rows)
    ready = deque()
    active = {}
    try:
        while not stopping():
            while len(active) < width and not stopping():
                if ready:
                    idx, row = ready.popleft()
                else:
                    item = next(source, None)
                    if item is None:
                        break
                    idx, row = item
                    done = db.execute("SELECT conversation FROM finished WHERE idx=?", (idx,)).fetchone()
                    if done:
                        if done[0] != row["conversation_id"]:
                            raise ValueError(f"Resume conversation mismatch at row {idx}")
                        continue
                with db:
                    request = original.next_request(db, idx, row, teacher)
                if request is not None:
                    if stopping():
                        return False
                    request_id = f"{idx}/{request['pos']}"
                    teacher.submit(request_id, request)
                    active[request_id] = request

            if stopping():
                return False
            if not active:
                return True
            # A single step can finish several requests. Commit them together before admitting follow-ups.
            with db:
                for request_id, output in teacher.step():
                    request = active.pop(request_id)
                    save_result(db, request, output, teacher, revision)
                    ready.append((request["idx"], request["row"]))
        return False
    finally:
        if active:
            teacher.abort(list(active))
