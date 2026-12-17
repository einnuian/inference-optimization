"""Audit published corpus dispositions and a seeded sample of retained and excluded conversations."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import random

import pyarrow.parquet as pq

import corpus_overlap as overlap
import corpus_sources as source
import prepare_corpus as prep


def kind(reason):
    return ':'.join(reason.split(':')[:2]) if reason.startswith('evaluation:') else reason


def sampled_dispositions(path):
    counts, by_source, witnesses, sizes, kept_sizes, sampled = Counter(), Counter(), Counter(), Counter(), Counter(), defaultdict(list)
    split_by_group = {}
    excluded_evaluation_groups, retained_inputs = set(), set()
    split_rows = Counter()
    population = Counter()
    rng = random.Random(42)
    with gzip.open(path, 'rt', encoding='utf-8') as rows:
        for line in rows:
            item = json.loads(line)
            gid, reason, split = item['group_id'], item['reason'], item['split']
            key = kind(reason)
            counts[reason.split(':',1)[0]] += 1
            by_source[(item['source'], reason.split(':',1)[0])] += 1
            sizes[gid] += 1
            if reason.startswith('evaluation:'):
                witnesses[reason] += 1
                excluded_evaluation_groups.add(gid)
            if reason == 'included':
                if split not in prep.SPLIT_WEIGHTS or split_by_group.setdefault(gid,split) != split:
                    raise ValueError(f'Cross-split or invalid retained group {gid}')
                fingerprint = item['input_sequence_sha256']
                if not fingerprint or fingerprint in retained_inputs:
                    raise ValueError(f'Missing or repeated input fingerprint for {item["id"]}')
                retained_inputs.add(fingerprint)
                split_rows[split] += 1
                kept_sizes[gid] += 1
                if split != 'train':
                    continue
            elif split is not None:
                raise ValueError(f'Excluded row assigned to split {split}')
            population[key] += 1
            n = population[key]
            if n <= 3:
                sampled[key].append(item)
            else:
                index = rng.randrange(n)
                if index < 3:
                    sampled[key][index] = item
    if not excluded_evaluation_groups.isdisjoint(split_by_group):
        raise ValueError('An evaluation-excluded family has a retained conversation')
    return counts, by_source, witnesses, sizes, kept_sizes, sampled, split_rows, Counter(split_by_group.values())


def fetch_samples(raw, selected):
    by_shard = defaultdict(dict)
    for gid, bucket in selected.items():
        for item in bucket:
            revision, relative = item['id'].split('/',1)
            shard, position = relative.rsplit(':',1)
            if revision != source.REVISION:
                raise ValueError('Unexpected OPB revision')
            by_shard[shard][int(position)] = (gid,item)
    for name, requests in by_shard.items():
        table = pq.ParquetFile(raw / 'open-perfectblend' / name)
        start = 0
        for ordinal in range(table.num_row_groups):
            length = table.metadata.row_group(ordinal).num_rows
            picks = sorted(p for p in requests if start <= p < start + length)
            if picks:
                data = table.read_row_group(ordinal, columns=['source','conversations'])
                for position in picks:
                    label,item = requests[position]
                    row = data.slice(position-start,1).to_pylist()[0]
                    if row['source'] != item['source'] or overlap.digest(prep.compact(row['conversations'])) != item['conversation_sha256']:
                        raise ValueError(f'Raw record mismatch for {item["id"]}')
                    yield label,item,row['conversations']
            start += length


def strata_summary(cells):
    dist = defaultdict(Counter)
    for key,n in cells.items():
        split, cell = key.split('/',1)
        dist[cell][split] += n
    all_cells = []
    for cell,values in dist.items():
        total = sum(values.values())
        delta = {s:values[s] - total * w / 40 for s,w in prep.SPLIT_WEIGHTS.items()}
        all_cells.append(dict(cell=cell, total=total, split_rows=dict(values), deviation_rows=delta,
                              maximum_absolute_percentage_points=100 * max(abs(v) for v in delta.values())/total))
    return dict(cells=len(dist), smallest=sorted(all_cells,key=lambda v:(v['total'],v['cell']))[:4],
                largest=sorted(all_cells,key=lambda v:(-v['total'],v['cell']))[:4],
                largest_deviations_for_cells_with_100_rows=sorted((c for c in all_cells if c['total']>=100),
                    key=lambda v:(-v['maximum_absolute_percentage_points'],v['cell']))[:6])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('corpus','raw','benchmarks','speed','output'):
        parser.add_argument('--'+key,type=Path,required=True)
    args = parser.parse_args()
    manifest=json.loads((args.corpus/'manifest.json').read_text())
    if manifest['coverage_status'] != 'registered-native-protocol' or args.output.exists():
        raise ValueError('Expected a verified corpus and a fresh audit output')
    counts,by_source,witnesses,group_sizes,kept,samples,rows,groups=sampled_dispositions(args.corpus/'disposition.jsonl.gz')
    if sum(counts.values()) != source.EXPECTED_ROWS or dict(counts) != manifest['dispositions']:
        raise ValueError('Disposition counts differ from the published corpus')
    if dict(rows) != manifest['split_rows'] or dict(groups) != manifest['split_groups']:
        raise ValueError('Split row or group counts differ from the disposition ledger')
    if {f'{s}/{r}':n for (s,r),n in by_source.items()} != manifest['source_dispositions']:
        raise ValueError('Published source-level dispositions differ from the compressed ledger')
    index,coverage=prep.index_evaluations(args.benchmarks,args.raw,args.speed)
    if coverage != manifest['evaluation_coverage']:
        raise ValueError('Audit benchmark coverage differs from the registered corpus')
    wanted = {v['reason'].split(':',2)[2] for b in samples.values() for v in b if v['reason'].startswith('evaluation:')}
    text_for_witness={w:t for t,w in index.records.items() if w in wanted}
    if set(text_for_witness) != wanted:
        raise ValueError('A registered benchmark witness could not be resolved')
    reviews=[]
    for label,item,turns in fetch_samples(args.raw,samples):
        turns = turns or []
        event=dict(source=item['source'],id=item['id'],group_id=item['group_id'],raw_group_size=group_sizes[item['group_id']],
                   retained_group_size=kept[item['group_id']],split=item['split'],decision=item['reason'],
                   family_ids=item['source_family_ids'][:3])
        user=next((t.get('value','') for t in turns if isinstance(t,dict) and t.get('from') in ('human','user')), '')
        event['user_excerpt']=' '.join(user.split())[:160] if isinstance(user,str) else ''
        strings=[(i, t['from'],overlap.normalized(t['value'])) for i,t in enumerate(turns)
                 if isinstance(t,dict) and isinstance(t.get('value'),str) and 'from' in t]
        if label.startswith('evaluation:'):
            witness=text_for_witness[item['reason'].split(':',2)[2]]
            event.update(benchmark_excerpt=witness[:160], benchmark_normalized_tokens=len(witness.split()))
            direct=[]
            for pos,role,t in strings:
                method=overlap.similarity(t,witness,True)
                if method:
                    direct.append(dict(position=pos,role=role,method=method,turn_excerpt=t[:160],tokens=len(t.split())))
            event['direct_witnesses']=direct
            event['requires_family_or_upstream_trace']=not bool(direct)
        elif label=='included':
            event['replayed_hits']=[h for _,_,t in strings if t and (h:=index.match(t))]
            if event['replayed_hits']:
                raise ValueError(f'Retained sampled source row matches a benchmark: {item["id"]}')
        reviews.append(event)
    summary=dict(audit_script_sha256=source.sha_file(Path(__file__)),
                 corpus_manifest_sha256=source.sha_file(args.corpus/'manifest.json'),coverage=manifest['coverage_status'],
                 total_dispositions=sum(counts.values()),dispositions=counts,source_dispositions=manifest['source_dispositions'],
                 source_split_rows=manifest['source_split_rows'],split_rows=manifest['split_rows'],split_groups=manifest['split_groups'],
                 nested_rows=manifest['nested_rows'],nested_groups=manifest['nested_groups'], strata=strata_summary(manifest['split_strata_rows']),
                 group_extremes=dict(total=len(group_sizes),singletons=sum(n==1 for n in group_sizes.values()),largest=group_sizes.most_common(10),
                                    retained=len(kept),retained_singletons=sum(n==1 for n in kept.values()),largest_retained=kept.most_common(10)),
                 most_common_exclusion_witnesses=witnesses.most_common(12),sample=reviews)
    with args.output.open('x',encoding='utf-8') as out:
        json.dump(summary,out,indent=2,ensure_ascii=False)
        out.write('\n')


if __name__=='__main__':
    main()
