"""Real Transformers.generate integration with a tiny random CPU model.

This proves mask wiring and EOS handling, not the trained Qwen's accuracy.
"""
import json

import pytest


def test_generate_masks_preferred_early_eos_and_emits_valid_json():
    torch = pytest.importorskip("torch")
    pytest.importorskip("lmformatenforcer")
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import GPT2Config, GPT2LMHeadModel, LogitsProcessor, PreTrainedTokenizerFast
    from agent.format_constraints import ToolFormatConstraint, validate_completion

    chars = [chr(i) for i in range(32, 127)] + ["\n"]
    vocab = {text: index for index, text in enumerate(["[UNK]", "[EOS]", *chars])}
    raw = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    raw.pre_tokenizer = pre_tokenizers.Split("", behavior="isolated")
    raw.decoder = decoders.Fuse()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="[UNK]", eos_token="[EOS]")
    tools = [{"type": "function", "function": {"name": "respond_to_user", "parameters": {
        "type": "object", "properties": {"message": {"type": "string"}}, "required": ["message"],
        "additionalProperties": False}}}]
    target = '<tool_call>\n' + json.dumps({"name": "respond_to_user", "arguments": {
        "message": 'Status is "processed".'}}) + '\n</tool_call>'
    target_ids = tokenizer.encode(target, add_special_tokens=False)
    constraint = ToolFormatConstraint(tokenizer)
    callback, schema, _ = constraint.prepare(tools)

    class PreferPrematureEOS(LogitsProcessor):
        def __call__(self, input_ids, scores):
            bias = torch.zeros_like(scores)
            index = input_ids.shape[1] - 1
            if index < len(target_ids):
                bias[:, target_ids[index]] = 100
            bias[:, tokenizer.eos_token_id] = 1000
            return scores + bias  # Preserve the grammar's -inf mask.

    torch.manual_seed(1)
    model = GPT2LMHeadModel(GPT2Config(vocab_size=len(tokenizer), n_positions=256,
        n_embd=16, n_layer=1, n_head=1, eos_token_id=tokenizer.eos_token_id)).eval()
    prompt = torch.tensor([[tokenizer.eos_token_id]])
    options = dict(do_sample=False, eos_token_id=tokenizer.eos_token_id,
                   pad_token_id=tokenizer.eos_token_id, logits_processor=[PreferPrematureEOS()])
    with torch.inference_mode():
        result = model.generate(prompt, attention_mask=torch.ones_like(prompt),
            prefix_allowed_tokens_fn=callback, max_new_tokens=len(target_ids)+1, **options)
    assert result[0, -1] == tokenizer.eos_token_id
    text = tokenizer.decode(result[0, 1:], skip_special_tokens=True)
    assert text == target
    assert validate_completion(text, schema)["arguments"]["message"] == 'Status is "processed".'
    # A short budget must not manufacture a valid end or pretend completion.
    callback, _, _ = constraint.prepare(tools)
    with torch.inference_mode():
        short = model.generate(prompt, attention_mask=torch.ones_like(prompt),
            prefix_allowed_tokens_fn=callback, max_new_tokens=10, **options)
    assert short[0, -1] != tokenizer.eos_token_id
