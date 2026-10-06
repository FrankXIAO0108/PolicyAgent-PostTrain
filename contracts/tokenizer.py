"""Shared legacy-tokenizer loading; saved artifacts are never rewritten."""
import json
from pathlib import Path


def load_tokenizer(model_path, tokenizer_factory, **kwargs):
    path = Path(model_path)
    config = json.loads((path / "tokenizer_config.json").read_text(encoding="utf-8-sig"))
    overrides = {}
    inventory = []
    if isinstance(config.get("extra_special_tokens"), list):
        inventory = json.loads((path / "tokenizer.json").read_text(encoding="utf-8-sig"))["added_tokens"]
        registered = {item["content"] for item in inventory}
        if not all(isinstance(token, str) and token in registered for token in config["extra_special_tokens"]):
            raise ValueError("Legacy extra special tokens missing from tokenizer.json")
        overrides["extra_special_tokens"] = {}
    tokenizer = tokenizer_factory.from_pretrained(model_path, **kwargs, **overrides)
    for item in inventory:
        if tokenizer.convert_tokens_to_ids(item["content"]) != item["id"]:
            raise ValueError("Tokenizer compatibility load changed saved token IDs")
    return tokenizer
