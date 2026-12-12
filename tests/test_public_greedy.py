from types import SimpleNamespace
import unittest

from training.reuse.public_greedy import key, match, tokenize


def public(text, answer, source="A"):
    return dict(status="success", source=source, id=text,
                conversations=[dict(role="user", content=text), dict(role="assistant", content=answer)])


def item(text, group):
    prompt = [dict(role="user", content=text)]
    return key(prompt), (text, group, "A", prompt)


class PublicData(unittest.TestCase):
    def test_exclude_validation_duplicates_and_wrong_source(self):
        c = dict(item(str(i), i) for i in range(6))
        rows = [public(str(i), "answer") for i in (0, 1, 2, 1)]
        rows.extend([public("3", "answer", "B"), public("4", "<think>extra"), public("5", "")])
        validation = {item("0", 0)[0]: {"blocked"}}
        fresh, counts, excluded = match(rows, c, validation)
        self.assertEqual(counts["validation_groups_found"], 1)
        self.assertEqual(counts["wrong_source"], 1)
        self.assertEqual(excluded, {1, 4, 5})
        self.assertEqual(set(fresh), {item("1", 1)[0], item("2", 2)[0]})

    def test_exclude_entire_group_after_later_match(self):
        c = dict(item(str(i), i//2) for i in range(6))
        rows = [public(str(i), "known" if i == 1 else "valid") for i in range(6)]
        fresh, counts, excluded = match(rows, c, {})
        index = SimpleNamespace(match=lambda text: text == "known")
        tokenizer = SimpleNamespace(apply_chat_template=lambda *args, **kwargs: [5],
                                    encode=lambda *args, **kwargs: [3, 4], all_special_ids=[],
                                    decode=lambda *args, **kwargs: "valid")
        pool = tokenize(c, fresh, index, tokenizer, excluded, counts)
        self.assertEqual(counts["answer_overlap"], 1)
        self.assertEqual([r["group_id"] for r in pool], [1, 2])
        self.assertNotIn("target_revision", pool[0])
