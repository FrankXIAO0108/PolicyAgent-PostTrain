"""Local tiny GPT-2 fixture. A constructed output head stabilizes protocol tests.

All samples still come from real model logits/multinomial; this hand-constructed,
task-specific fixture is NOT evidence that random/pretrained models learned tools.
"""
from pathlib import Path

import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

from mini_agent_rl.contracts import Task, canonical
from mini_agent_rl.llm.rollout import TextProtocol


def make_model(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    def command(tool, arguments):
        # Two true tokenizer pieces, followed by EOS. Do not reduce a whole
        # tool call to a single symbolic action token in the neural tests.
        return canonical({"tool": tool, "arguments": arguments}).replace(',"tool":', ',"tool": ')
    lookup = command("lookup", {})
    add = command("add", {"a": 7, "b": 9})
    correct = command("submit", {"answer": 16})
    incorrect = command("submit", {"answer": 17})
    lookup_observation = canonical({"stage": "add", "a": 7, "b": 9})
    add_observation = canonical({"stage": "submit", "answer": 16})
    texts = ["[UNK]", "[EOS]", "[PAD]", "[system]", "[user]", "[tool]", "[assistant]",
             *lookup.split(), *add.split(), *correct.split(), *incorrect.split(),
             canonical({"stage": "lookup"}), lookup_observation,
             add_observation, canonical({"stage": "done"}),
             canonical({"status": "INVALID_ACTION"}), canonical({"status": "INVALID_TOOL_PROTOCOL"})]
    vocab = {text: index for index, text in enumerate(dict.fromkeys(texts))}
    engine = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    engine.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=engine, unk_token="[UNK]", eos_token="[EOS]", pad_token="[PAD]")
    torch.manual_seed(11)
    model = GPT2LMHeadModel(GPT2Config(vocab_size=len(vocab), n_positions=256, n_embd=32,
                                     n_layer=1, n_head=2, resid_pdrop=0., embd_pdrop=0., attn_pdrop=0.,
                                     tie_word_embeddings=False, bos_token_id=None, eos_token_id=1,
                                     pad_token_id=2)).eval()
    codec = TextProtocol(tokenizer)
    task = Task("arithmetic-0", 1390851128, "Look up two numbers, add, then submit.")
    initial = codec.initial(task, canonical({"stage": "lookup"}))
    commands = {name: tokenizer.encode(text, add_special_tokens=False) for name, text in (
        ("lookup", lookup), ("add", add), ("correct", correct), ("incorrect", incorrect))}
    first = initial + commands["lookup"] + [1] + codec.observation(lookup_observation)
    second = first + commands["add"] + [1] + codec.observation(add_observation)
    states = []
    for prefix, name in ((initial, "lookup"), (first, "add")):
        ids = commands[name] + [1]
        states.extend((prefix + ids[:i], [token]) for i, token in enumerate(ids))
    states.append((second, [commands["correct"][0], commands["incorrect"][0]]))
    for name in ("correct", "incorrect"):
        ids = commands[name] + [1]
        states.extend((second + ids[:i], [token]) for i, token in enumerate(ids) if i > 0)
    with torch.no_grad():
        hidden = torch.stack([model.transformer(torch.tensor([ids])).last_hidden_state[0, -1] for ids, _ in states])
        targets = torch.full((len(states), len(vocab)), -12., dtype=torch.float64)
        for index, (_, allowed) in enumerate(states):
            targets[index, allowed] = 12.
        weights = torch.linalg.lstsq(hidden.double(), targets, driver="gelsd").solution.T
        model.lm_head.weight.copy_(weights.float())
        residual = (hidden @ model.lm_head.weight.T - targets.float()).abs().max().item()
        if residual > 1e-3:
            raise RuntimeError(f"Fixture projection residual: {residual}")
    model.save_pretrained(path, safe_serialization=True)
    tokenizer.save_pretrained(path)
    return task


def config(path, **overrides):
    return {"backend": "hf_causal_lm", "model_path": str(Path(path).resolve()), "device": "cpu",
            "seed": 7, "updates": 2, "group_size": 4, "max_steps": 3,
            "max_new_tokens_per_turn": 4, "max_completion_tokens": 64, "max_context_tokens": 256,
            "temperature": .8, "learning_rate": 1e-6, "beta": .02, "clip_epsilon": .2,
            "max_grad_norm": 1., "micro_batch_size": 1, **overrides}
