"""Offline, random-initialized causal LM for the CPU mixture study."""
from contextlib import contextmanager
from hashlib import sha256
import math
from pathlib import Path
import shutil
from uuid import uuid4

from .datasets import consumed_batch

CODEC = "utf8-byte-sft-v1"
PAD, BOS, SEP, EOS = 256, 257, 258, 259
VOCAB_SIZE = 260


def prefix_ids(prompt):
    return [BOS, *prompt.encode("utf-8"), SEP]


def target_ids(text):
    return [*text.encode("utf-8"), EOS]


def token_counts(row):
    supervised = len(target_ids(row["target"]))
    return len(prefix_ids(row["input"])) + supervised, supervised


def decode_generated(ids):
    ended = bool(ids) and type(ids[-1]) is int and ids[-1] == EOS
    pieces = ids[:-1] if ended else ids
    if any(type(token) is not int or not 0 <= token < 256 for token in pieces):
        return None, ended
    try:
        return bytes(pieces).decode("utf-8"), ended
    except UnicodeDecodeError:
        return None, ended


@contextmanager
def cpu_session():
    import torch

    original = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        yield
    finally:
        torch.set_num_threads(original)


def new_model(seed, model_cfg):
    import torch
    from transformers import GPT2Config, GPT2LMHeadModel

    if set(model_cfg) != {"context_length", "width", "heads", "layers"} or any(
        type(v) is not int or v < 1 for v in model_cfg.values()
    ):
        raise ValueError("Expected positive integer dimensions for the CPU model")
    if type(seed) is not int or model_cfg["width"] % model_cfg["heads"]:
        raise ValueError("Expected integer seed and width divisible by heads")
    config = GPT2Config(
        vocab_size=VOCAB_SIZE, n_positions=model_cfg["context_length"], n_embd=model_cfg["width"],
        n_layer=model_cfg["layers"], n_head=model_cfg["heads"], resid_pdrop=0., embd_pdrop=0.,
        attn_pdrop=0., pad_token_id=PAD, bos_token_id=BOS, eos_token_id=EOS, use_cache=False,
    )
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.default_generator.manual_seed(seed)
        return GPT2LMHeadModel(config).float().eval()


def _batch(rows, context_length):
    import torch

    inputs, labels = [], []
    for row in rows:
        prompt, target = prefix_ids(row["input"]), target_ids(row["target"])
        inputs.append(prompt + target)
        labels.append([-100] * len(prompt) + target)
    width = max(map(len, inputs))
    if width > context_length:
        raise ValueError("Encoded example exceeds the model context")
    mask = [[1] * len(row) + [0] * (width - len(row)) for row in inputs]
    for row, target in zip(inputs, labels):
        padding = width - len(row)
        row.extend([PAD] * padding)
        target.extend([-100] * padding)
    return tuple(torch.tensor(v, dtype=torch.long, device="cpu") for v in (inputs, mask, labels))


def _nll(model, input_ids, attention_mask, labels):
    import torch.nn.functional as functional

    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits[:, :-1]
    targets = labels[:, 1:]
    count = int((targets != -100).sum())
    loss = functional.cross_entropy(logits.reshape(-1, VOCAB_SIZE), targets.reshape(-1), reduction="sum")
    return loss, count


def target_nll(model, row):
    import torch

    with torch.inference_mode():
        loss, count = _nll(model, *_batch([row], model.config.n_positions))
    return float(loss), count


def predict(model, prompt, max_new_tokens):
    import torch

    prefix = prefix_ids(prompt)
    if type(max_new_tokens) is not int or max_new_tokens < 1:
        raise ValueError("Expected a positive integer generation budget")
    if len(prefix) + max_new_tokens - 1 > model.config.n_positions:
        raise ValueError("Generation budget exceeds the model context")
    generated = []
    with torch.inference_mode():
        for _ in range(max_new_tokens):
            tokens = torch.tensor([prefix + generated], dtype=torch.long, device="cpu")
            token = int(model(input_ids=tokens, attention_mask=torch.ones_like(tokens)).logits[0, -1].argmax())
            generated.append(token)
            if token == EOS:
                break
    return generated, *decode_generated(generated)


def fit(model, mixture, training):
    import torch

    if set(training) != {"batch_size", "epochs", "learning_rate"}:
        raise ValueError("Expected batch_size, epochs and learning_rate")
    size, epochs, lr = (training[k] for k in ("batch_size", "epochs", "learning_rate"))
    if any(type(v) is not int or v < 1 for v in (size, epochs)) or (
        type(lr) not in (int, float) or not math.isfinite(lr) or lr <= 0
    ):
        raise ValueError("Invalid optimizer or batch configuration")
    rows = mixture["rows"]
    if not rows or len(rows) % size or any(r["split"] != "TRAIN" for r in rows):
        raise ValueError("Expected a nonempty training split with full batches")
    if any(token_counts(r)[0] > model.config.n_positions for r in rows):
        raise ValueError("Training example exceeds model context")
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.)
    events, losses = [], []
    model.train()
    try:
        for _ in range(epochs):
            for start in range(0, len(rows), size):
                batch = rows[start:start + size]
                inputs, mask, labels = _batch(batch, model.config.n_positions)
                total, count = _nll(model, inputs, mask, labels)
                loss = total / count
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite SFT loss")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if any(not torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):
                    raise FloatingPointError("Nonfinite SFT gradient")
                optimizer.step()
                identities = [(r["source"], r["id"]) for r in batch]
                events.append(consumed_batch(len(events), identities, mask, labels))
                losses.append(float(loss.detach()))
    finally:
        model.eval()
    return events, losses


def weights_sha256(model):
    digest = sha256()
    for name, tensor in sorted(model.state_dict().items()):
        array = tensor.detach().cpu().contiguous().numpy()
        digest.update(f"{name}|{array.dtype}|{array.shape}\n".encode("utf-8"))
        digest.update(array.tobytes())
    return digest.hexdigest()


def save_checkpoint(model, path):
    target = Path(path)
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    stage = target.parent / (".sft-checkpoint-" + uuid4().hex)
    stage.mkdir()
    try:
        model.save_pretrained(stage, safe_serialization=True)
        stage.rename(target)
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def load_checkpoint(path):
    from transformers import GPT2LMHeadModel

    path = Path(path).resolve()
    if not (path / "model.safetensors").is_file():
        raise ValueError("Expected a local CPU SFT safetensors checkpoint")
    model = GPT2LMHeadModel.from_pretrained(path, local_files_only=True, use_safetensors=True)
    config = model.config
    if (config.vocab_size, config.pad_token_id, config.bos_token_id, config.eos_token_id) != (VOCAB_SIZE, PAD, BOS, EOS):
        raise ValueError("Checkpoint vocabulary is incompatible with the byte codec")
    return model.cpu().eval()
