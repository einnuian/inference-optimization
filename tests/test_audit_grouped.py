import gzip
import json
from pathlib import Path
import tempfile
import unittest

from audit_grouped import sampled_dispositions


class AuditTests(unittest.TestCase):
    def audit(self, rows):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'disposition.jsonl.gz'
            with gzip.open(path,'wt') as out:
                for idx,(group,split,reason,fingerprint) in enumerate(rows):
                    row = dict(id=str(idx),source='fixture',group_id=group,split=split,reason=reason,
                               input_sequence_sha256=fingerprint)
                    out.write(json.dumps(row)+'\n')
            return sampled_dispositions(path)

    def test_full_ledger_invariants_hold_for_groups_and_duplicates(self):
        safe = [('alpha','train','included','a'), ('alpha','train','included','b'),
                ('alpha',None,'duplicate-input-sequence','a'), ('beta','test','included','c'),
                ('gamma',None,'evaluation:normalized-exact:fixture/one','d')]
        *_,samples,split_rows,split_groups = self.audit(safe)
        self.assertEqual(split_rows,{'train':2,'test':1})
        self.assertEqual(split_groups,{'train':1,'test':1})
        self.assertEqual({x['id'] for x in samples['included']},{'0','1'})
        variants = [(("gamma","train","included","e"),'evaluation-excluded'),
                    (("delta","train","included","b"),'repeated input'),
                    (("alpha","test","included","z"),'Cross-split')]
        for extra,reason in variants:
            with self.subTest(extra=extra), self.assertRaisesRegex(ValueError,reason):
                self.audit(safe+[extra])


if __name__=='__main__':
    unittest.main()
