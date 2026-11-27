"""Mechanical A/B comparison; changed response completeness requires analyst review."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def action(row):
    if not row['format_valid']:
        return None
    if row['category']=='NATIVE_TEXT':
        return ('communication', row['text'])
    call=row['call']
    if call['name']=='respond_to_user' and set(call['arguments'])=={'message'}:
        return ('communication',call['arguments']['message'])
    return ('tool',call)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cases',type=Path,required=True)
    ap.add_argument('--results',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args()
    cases=json.loads(args.cases.read_text(encoding='utf-8'))['cases']
    manifest=json.loads((args.results/'manifest.json').read_text(encoding='utf-8'))
    assert hashlib.sha256(args.cases.read_bytes()).hexdigest()==manifest['cases_sha256']
    assert len(list(args.results.glob('t*_*.json')))==2*len(cases)
    summary=json.loads((args.results/'summary.json').read_text(encoding='utf-8'))
    assert summary['status']=='COMPLETED' and summary['pairs_count']==len(cases)
    pairs=[]
    counts={}
    for c in cases:
        off,on=(json.loads((args.results/f'{c["case_id"]}_{m}.json').read_text(encoding='utf-8')) for m in ['off','on'])
        assert off['prompt_sha256']==on['prompt_sha256'] and off['seed']==on['seed']==c['seed']
        identical=off['text']==on['text'] and off['finish_reason']==on['finish_reason']
        paired={'case_id':c['case_id'],'task_id':c['task_id'],'group':c['group'],'source_category':c['category'],
            'off_valid':off['format_valid'],'on_valid':on['format_valid'],
            'off_category':off['category'],'on_category':on['category'],
            'same_text':identical,'same_semantic_action':action(off)==action(on) if off['format_valid'] and on['format_valid'] else None,
            'off_seconds':off['seconds'],'on_seconds':on['seconds'],
            'off_tokens':off['completion_tokens'],'on_tokens':on['completion_tokens'],
            'off_matches_history':off['text']==c['historical_response']['text'],
            'completeness_change':'UNCHANGED_FROM_OFF' if identical else 'REVIEW_REQUIRED'}
        if not identical or not off['format_valid'] or not on['format_valid']:
            paired['review_evidence']={'off':off['text'],'on':on['text'],'public_recent_messages':c['messages'][-4:]}
        pairs.append(paired)
    for group in sorted({p['group'] for p in pairs} | {'all'}):
        rows=[p for p in pairs if group=='all' or p['group']==group]
        counts[group]={'pairs':len(rows),'tasks':len({p['task_id'] for p in rows}),
            'off_valid':sum(p['off_valid'] for p in rows),'on_valid':sum(p['on_valid'] for p in rows),
            'same_text':sum(p['same_text'] for p in rows),
            'same_semantic_action':sum(p['same_semantic_action'] is True for p in rows),
            'off_categories':dict(Counter(p['off_category'] for p in rows)),
            'on_categories':dict(Counter(p['on_category'] for p in rows)),
            'off_seconds':sum(p['off_seconds'] for p in rows),'on_seconds':sum(p['on_seconds'] for p in rows)}
    args.output.mkdir(exist_ok=False)
    (args.output/'comparison.json').write_text(json.dumps({'counts':counts,'pairs':pairs},ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(counts,indent=2))


if __name__=='__main__':
    main()
