"""Only selected model decisions may receive labels, including after normalization."""
from copy import deepcopy

import pytest

from contracts.supervision import message_loss_masks
from src.training.run_teacher_sft import build_chat, tokenize_row, to_chat_messages
from src.training.sft_release import _normalize_messages
from test_run_teacher_sft import QwenStyleTokenizer, FakeTokenizer


def messages():
    return [
        {"role": "user", "content": "The repeated phrase is target text.", "loss_mask": 0},
        {"role": "assistant", "content": "target text", "loss_mask": 0},
        {"role": "user", "content": "Please continue.", "loss_mask": 0},
        {"role": "assistant", "tool_calls": [{"id": "read", "name": "lookup", "arguments": {"id": "x"}}], "loss_mask": 0},
        {"role": "tool", "content": "target text", "loss_mask": 0},
        {"role": "assistant", "content": "target text", "loss_mask": 1},
    ]


@pytest.mark.parametrize("tool_target", [False, True])
def test_release_chat_and_tokenization_preserve_only_last_target(tool_target):
    source = messages()
    if tool_target:
        source[-1] = {"role": "assistant", "tool_calls": [{"id": "write", "name": "submit", "arguments": {"id": "x"}}], "loss_mask": 1}
    normalized = _normalize_messages(source, "extension:mask")
    assert [m["loss_mask"] for m in normalized] == [0, 0, 0, 0, 0, 1]
    chat = build_chat({"system_policy": "target text belongs to policy too", "messages": normalized})
    tokenizer = QwenStyleTokenizer()
    batch = tokenize_row(tokenizer, chat, [], 10000)
    rendered = tokenizer.apply_chat_template(chat, tokenize=False)
    target_start = rendered.rfind("<|im_start|>assistant\n")
    offsets = tokenizer(rendered)["offset_mapping"]
    labelled = [(a, b) for (a, b), label in zip(offsets, batch["labels"]) if label != -100]
    assert labelled and all(a >= target_start for a, _ in labelled)
    assert batch["input_ids"] == tokenizer(rendered)["input_ids"]
    assert any(label == -100 for label in batch["labels"])
    assert source[1]["loss_mask"] == 0  # No mutation of evidence.


def test_mask_metadata_does_not_change_existing_all_assistant_token_targets():
    raw = messages()
    for message in raw:
        message["loss_mask"] = int(message["role"] == "assistant")
    masked = build_chat({"system_policy": "Policy", "messages": raw})
    legacy = build_chat({"system_policy": "Policy", "messages": [{k: v for k, v in m.items() if k != "loss_mask"} for m in raw]})
    for tokenizer in (QwenStyleTokenizer(), FakeTokenizer()):
        assert tokenize_row(tokenizer, masked, [], 10000) == tokenize_row(tokenizer, legacy, [], 10000)


def test_explicit_native_arguments_keep_runtime_objects_and_legacy_default():
    row = {"system_policy": "Policy", "messages": messages()}
    native = build_chat(row | {"tool_arguments_format": "object"})
    legacy = build_chat(row)
    assert native[4]["tool_calls"][0]["function"]["arguments"] == {"id": "x"}
    assert legacy[4]["tool_calls"][0]["function"]["arguments"] == '{"id":"x"}'
    with pytest.raises(ValueError, match="arguments format"):
        build_chat(row | {"tool_arguments_format": "guess"})


@pytest.mark.parametrize("role,mask", [("assistant", True), ("assistant", "0"), ("assistant", 2),
                                       ("assistant", None), ("user", 1), ("tool", 1), ("system", 1)])
def test_invalid_masks_fail_before_release_or_tokenization(role, mask):
    raw = [{"role": role, "content": "content", "loss_mask": mask}]
    for operation in [lambda: _normalize_messages(raw, "task"),
                      lambda: build_chat({"system_policy": "Policy", "messages": raw}),
                      lambda: tokenize_row(FakeTokenizer(), raw, [], 100)]:
        with pytest.raises(ValueError):
            operation()


def test_partial_selective_masks_cannot_silently_train_unannotated_host():
    raw = messages()
    del raw[-1]["loss_mask"]
    with pytest.raises(ValueError, match="every assistant"):
        message_loss_masks(raw)


def test_empty_targets_and_oversize_fail_without_truncation():
    raw = messages()
    raw[-1]["loss_mask"] = 0
    with pytest.raises(ValueError, match="no assistant targets"):
        _normalize_messages(raw, "task")
    chat = build_chat({"system_policy": "Policy", "messages": messages()})
    before = deepcopy(chat)
    with pytest.raises(ValueError, match="max_length"):
        tokenize_row(QwenStyleTokenizer(), chat, [], 2)
    assert chat == before


def test_inconsistent_native_mask_length_is_rejected():
    class Broken(FakeTokenizer):
        def apply_chat_template(self, *args, **kwargs):
            return {"input_ids": [1, 2], "assistant_tokens_mask": [True]}
    with pytest.raises(ValueError, match="different lengths"):
        tokenize_row(Broken(), [{"role": "assistant", "content": "x"}], [], 10)


@pytest.mark.parametrize("corruption", ["wrong_id", "overlap", "orphan", "mixed"])
def test_normalization_cannot_misbind_results_or_discard_mixed_output(corruption):
    call = {"role": "assistant", "content": "", "tool_calls": [{"id": "a", "name": "read", "arguments": {}}]}
    result = {"role": "tool", "id": "a", "content": "answer"}
    raw = [call, result]
    if corruption == "wrong_id":
        result["id"] = "b"
    elif corruption == "overlap":
        raw.insert(1, {"role": "assistant", "tool_calls": [{"id": "b", "name": "read", "arguments": {}}]})
    elif corruption == "orphan":
        raw = [result]
    else:
        call["content"] = "A narration that must not be silently dropped"
    with pytest.raises(ValueError):
        to_chat_messages(raw)
    with pytest.raises(ValueError):
        _normalize_messages(raw, "task")


def test_legacy_positional_result_and_final_proposal_remain_supported():
    raw = [{"role": "assistant", "tool_calls": [{"id": "a", "name": "read", "arguments": {}}]},
           {"role": "tool", "content": "answer"},
           {"role": "assistant", "tool_calls": [{"id": "b", "name": "write", "arguments": {}}]}]
    assert to_chat_messages(raw)[1]["tool_call_id"] == "a"
    assert to_chat_messages(_normalize_messages(raw, "task"))[1]["tool_call_id"] == "a"


def test_explicit_tool_result_ids_and_policy_whitespace_survive_normalization():
    raw = [{"role": "assistant", "tool_calls": [{"id": "a", "name": "read", "arguments": {}}]},
           {"role": "tool", "id": "a", "content": "answer"}, {"role": "assistant", "content": "Done"}]
    normalized = _normalize_messages(raw, "task")
    assert normalized[1]["id"] == "a"
    assert build_chat({"system_policy": "\nPolicy\n ", "messages": normalized})[0]["content"] == "\nPolicy\n "
    normalized[1].update(id=None, tool_call_id="wrong")
    with pytest.raises(ValueError, match="mismatched"):
        to_chat_messages(normalized)


@pytest.mark.parametrize("with_history", [False, True])
def test_generation_prompt_header_never_receives_labels(with_history):
    class WithPrompt(QwenStyleTokenizer):
        def apply_chat_template(self, chat, tools=None, tokenize=False, **kwargs):
            result = super().apply_chat_template(chat, tools=tools, tokenize=tokenize, **kwargs)
            if not tokenize and kwargs.get("add_generation_prompt"):
                result += "<|im_start|>assistant\n"
            return result
    source = messages() if with_history else messages()[-2:]
    if not with_history:
        source[0] = {"role": "user", "content": "Please explain.", "loss_mask": 0}
    chat = build_chat({"system_policy": "Policy", "messages": source})
    tokenizer = WithPrompt()
    prompt = tokenizer.apply_chat_template(chat[:-1], tokenize=False, add_generation_prompt=True)
    full = tokenizer.apply_chat_template(chat, tokenize=False)
    batch = tokenize_row(tokenizer, chat, [], 10000)
    supervised = [start for (start, _), label in zip(tokenizer(full)["offset_mapping"], batch["labels"]) if label != -100]
    assert supervised and min(supervised) >= len(prompt)
