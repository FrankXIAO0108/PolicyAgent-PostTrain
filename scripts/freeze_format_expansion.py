"""Freeze 72 balanced-task and 28 risk-enriched natural contexts, before A/B."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

from contracts.tool_output import tool_payload


def main():
    root = Path('_local_private_runs/sft_paired_eval_20261107/results/run-v1')
    out = Path('_local_private_runs/format_ab_expanded_20261108')
    out.mkdir(exist_ok=False)
    rows, seen, source_hashes = [], set(), {}
    for p in sorted(root.glob('task-*/sft/actor.jsonl')):
        task, trial = p.parent.parent.name.split('-')[1::2]
        source_hashes[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
        for line in p.read_text(encoding='utf-8').splitlines():
            r = json.loads(line)
            h = hashlib.sha256(json.dumps({'messages': r['messages'], 'tools': r['tools']}, sort_keys=True).encode()).hexdigest()
            if h in seen:
                continue
            seen.add(h)
            text = r['response']['text']
            message = ''
            try:
                call = tool_payload(text)
                name = call['name']
                category = ('communication' if name == 'respond_to_user' else 'write'
                            if name.startswith(('modify_', 'cancel_', 'return_', 'exchange_')) else 'read')
                message = call['arguments'].get('message', '')
            except ValueError:
                category = 'malformed' if '<tool_call' in text else 'native_text'
            rows.append({'case_id': f't{task}_trial{trial}_turn{r["turn"]}', 'task_id': task,
                'source': str(p), 'source_sha256': source_hashes[str(p)], 'input_hash': h,
                'seed': r['seed'], 'messages': r['messages'], 'tools': r['tools'],
                'historical_response': r['response'], 'category': category,
                'has_quotes': '"' in message, 'long_output': r['response']['usage']['completion_tokens'] >= 256})
    rng = random.Random(20261108)
    selected, used = [], set()

    def take(candidates, count, group):
        pool = [r for r in candidates if r['input_hash'] not in used]
        rng.shuffle(pool)
        assert len(pool) >= count, (group, len(pool), count)
        for row in pool[:count]:
            selected.append(row | {'group': group})
            used.add(row['input_hash'])

    # Keep native/malformed contexts exclusively in the risk stratum.
    for task in sorted({r['task_id'] for r in rows}, key=int):
        pool = [r for r in rows if r['task_id'] == task and r['category'] not in {'native_text', 'malformed'}]
        take([r for r in pool if r['category']=='read'], 1, 'balanced')
        take([r for r in pool if r['category']=='communication'], 1, 'balanced')
        writes = [r for r in pool if r['category']=='write']
        take(writes if writes else pool, 1, 'balanced')
        take(pool, 1, 'balanced')
    take([r for r in rows if r['category']=='malformed'], 1, 'risk_malformed')
    take([r for r in rows if r['category']=='native_text'], 3, 'risk_native_handoff')
    take([r for r in rows if r['has_quotes']], 12, 'risk_quotes')
    take([r for r in rows if r['long_output']], 12, 'risk_long')
    rng.shuffle(selected)
    assert len(selected)==100 and len(used)==100
    prior=json.loads(Path('_local_private_runs/format_ab_20261108/cases.json').read_text(encoding='utf-8'))
    d={k:v for k,v in prior.items() if k!='cases'}
    d.update(cases=selected, selection_seed=20261108,
             selection='72 task/category balanced +28 natural risk-enriched; not population-random',
             audit={'source_files':len(source_hashes),'unique_inputs':len(rows),
                    'categories':dict(Counter(r['category'] for r in rows)),
                    'selected_groups':dict(Counter(r['group'] for r in selected)),
                    'selected_categories':dict(Counter(r['category'] for r in selected)),
                    'selected_tasks':len({r['task_id'] for r in selected})})
    (out/'cases.json').write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf-8')
    (out/'source_hashes.json').write_text(json.dumps(source_hashes,indent=2),encoding='utf-8')
    print(json.dumps(d['audit']))
    print('cases_sha256',hashlib.sha256((out/'cases.json').read_bytes()).hexdigest())


if __name__=='__main__':
    main()
