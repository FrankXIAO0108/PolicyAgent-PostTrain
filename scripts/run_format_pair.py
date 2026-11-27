"""Frozen-context, full-weight A/B inference. No API or business tool execution."""
import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import sys
import time

from agent.format_constraints import ToolFormatConstraint, tool_schema, validate_completion
from contracts.model_loading import load_model_config
from contracts.tokenizer import load_tokenizer


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def directory_digest(path):
    h = hashlib.sha256()
    for p in sorted(path.rglob('*'), key=lambda p: p.relative_to(path).as_posix()):
        if p.is_file():
            h.update(p.relative_to(path).as_posix().encode() + b'\0')
            with p.open('rb') as stream:
                for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
                    h.update(chunk)
            h.update(b'\0')
    return h.hexdigest().upper()


def save(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)


def classify(text, ended, schema):
    if not ended:
        return {'format_valid': False, 'category': 'TOKEN_BUDGET_EXHAUSTED'}
    # Native Retail permits ordinary customer messages, notably the handoff
    # notice after transfer_to_human_agents. Lack of JSON is not a JSON error.
    if text.strip() and '<tool_call' not in text and '</tool_call>' not in text:
        return {'format_valid': True, 'category': 'NATIVE_TEXT', 'message': text}
    try:
        call = validate_completion(text, schema)
        return {'format_valid': True, 'category': 'VALID_TOOL_CALL', 'call': call}
    except Exception as exc:
        return {'format_valid': False, 'category': 'FORMAT_OR_SCHEMA_ERROR', 'error_type': type(exc).__name__}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cases', type=Path, required=True)
    ap.add_argument('--model', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    try:
        cases = json.loads(args.cases.read_text(encoding='utf-8'))
        assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        free, total = torch.cuda.mem_get_info()
        assert free > 20 * 1024**3, 'Insufficient GPU headroom'
        torch.manual_seed(20261108)
        x = torch.randn(32, 32, device='cuda', dtype=torch.bfloat16)
        assert torch.isfinite(x @ x).all()
        actual_hash = directory_digest(args.model)
        assert actual_hash == cases['model_sha256'], 'Model hash mismatch'
        manifest = {'scope': 'FROZEN_CONTEXT_FORMAT_AB_NOT_END_TO_END_EVALUATION',
                    'model_sha256': actual_hash, 'cases_sha256': digest(args.cases),
                    'command': sys.argv, 'upstream_commit': cases['upstream_commit'],
                    'project_commit': cases['project_commit'], 'smoke': args.smoke,
                    'gpu': torch.cuda.get_device_name(), 'free_bytes': free, 'total_bytes': total,
                    'versions': {n: version(n) for n in ['torch', 'transformers', 'lm-format-enforcer', 'jsonschema']},
                    'kernel_witness_finite': True,
                    'source_sha256': {str(p): digest(p) for p in [Path(__file__), Path('agent/format_constraints.py'),
                        Path('contracts/tool_output.py'), Path('contracts/tokenizer.py'), Path('contracts/model_loading.py')]}}
        save(args.output/'manifest.json', manifest)
        tokenizer = load_tokenizer(args.model, AutoTokenizer, local_files_only=True, trust_remote_code=False)
        config, receipt = load_model_config(args.model, AutoConfig)
        model = AutoModelForCausalLM.from_pretrained(args.model, config=config, dtype=torch.bfloat16,
            local_files_only=True, trust_remote_code=False).to('cuda').eval()
        if receipt['saved_rope_parameters'] is not None:
            expected = 1 / (receipt['effective_rope_theta'] ** (torch.arange(0, config.head_dim, 2,
                device='cuda', dtype=torch.float32)/config.head_dim))
            torch.testing.assert_close(model.model.rotary_emb.inv_freq.float(), expected, rtol=1e-5, atol=1e-8)
        save(args.output/'model_loading.json', receipt)
        start = time.monotonic()
        constraint = ToolFormatConstraint(tokenizer)
        save(args.output/'constraint_init.json', {'seconds': time.monotonic()-start})
        selected = cases['cases'][:1] if args.smoke else cases['cases']
        results = []
        for index, case in enumerate(selected):
            prompt = tokenizer.apply_chat_template(case['messages'], tools=case['tools'],
                tokenize=False, add_generation_prompt=True)
            inputs = tokenizer(prompt, return_tensors='pt').to('cuda')
            size = inputs['input_ids'].shape[1]
            budget = cases['max_new_tokens']
            assert size + budget <= cases['context_limit']
            schema = tool_schema(case['tools'])
            for mode in (['off', 'on'] if index % 2 == 0 else ['on', 'off']):
                options = {}
                mask_time = [0., 0]
                constraint_receipt = None
                if mode == 'on':
                    callback, _, constraint_receipt = constraint.prepare(case['tools'])
                    def timed_callback(batch, ids):
                        t = time.monotonic()
                        allowed = callback(batch, ids)
                        mask_time[0] += time.monotonic()-t
                        mask_time[1] += 1
                        return allowed
                    options['prefix_allowed_tokens_fn'] = timed_callback
                torch.manual_seed(case['seed'])
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                start = time.monotonic()
                with torch.inference_mode():
                    output = model.generate(**inputs, max_new_tokens=budget, do_sample=False,
                        num_beams=1, repetition_penalty=1., pad_token_id=tokenizer.eos_token_id,
                        eos_token_id=tokenizer.eos_token_id, forced_eos_token_id=None, use_cache=True, **options)
                torch.cuda.synchronize()
                elapsed = time.monotonic()-start
                tokens = output[0, size:].tolist()
                text = tokenizer.decode(tokens, skip_special_tokens=True)
                ended = bool(tokens and tokens[-1] == tokenizer.eos_token_id)
                row = {'case_id': case['case_id'], 'group': case['group'], 'mode': mode,
                    'seed': case['seed'], 'prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest(),
                    'prompt_tokens': size, 'completion_tokens': len(tokens), 'token_ids': tokens,
                    'text': text, 'finish_reason': 'stop' if ended else 'length',
                    'seconds': elapsed, 'constraint_seconds': mask_time[0], 'constraint_calls': mask_time[1],
                    'peak_gpu_bytes': torch.cuda.max_memory_allocated(), 'constraint': constraint_receipt,
                    **classify(text, ended, schema)}
                save(args.output/f'{case["case_id"]}_{mode}.json', row)
                results.append(row)
                print(json.dumps({k: row[k] for k in ['case_id','mode','format_valid','category','completion_tokens','seconds']}), flush=True)
        pairs = []
        for case in selected:
            off, on = (next(r for r in results if r['case_id']==case['case_id'] and r['mode']==m) for m in ['off','on'])
            assert off['prompt_sha256'] == on['prompt_sha256']
            pairs.append({'case_id': case['case_id'], 'group': case['group'],
                          'off_valid': off['format_valid'], 'on_valid': on['format_valid'],
                          'same_call': off.get('call') == on.get('call') if off['format_valid'] and on['format_valid'] else None,
                          'same_text': off['text']==on['text'], 'off_seconds': off['seconds'], 'on_seconds': on['seconds']})
        save(args.output/'summary.json', {'status': 'COMPLETED', 'scope': manifest['scope'], 'pairs': pairs,
            'format_valid': {m: sum(r['format_valid'] for r in results if r['mode']==m) for m in ['off','on']},
            'pairs_count': len(pairs), 'model_generations': len(results), 'external_api_calls': 0,
            'business_tool_executions': 0})
    except Exception as exc:
        save(args.output/'failure.json', {'type': type(exc).__name__, 'detail': str(exc)})
        raise


if __name__ == '__main__':
    main()
