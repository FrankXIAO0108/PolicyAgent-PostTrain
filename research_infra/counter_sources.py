"""Hash-bound local checkpoint roles for counter-model follow-up studies."""
from hashlib import sha256
import json
import re

from . import sft_lm as lm
from .tracker import read_json, read_run


CHECKPOINT_FILES = {"checkpoint/config.json", "checkpoint/generation_config.json", "checkpoint/model.safetensors"}


def bind_counter_sources(root, cfg, role_variants, prompts, evaluation):
    """Resolve by role and seed, check source bytes, and exclude source train/eval states."""
    raw = (root / "report/comparison.json").read_bytes()
    if sha256(raw).hexdigest() != cfg["source_comparison_sha256"]:
        raise ValueError("Source comparison hash mismatch")
    report = json.loads(raw)
    if report["design"]["kind"] != "data_mixture":
        raise ValueError("Expected the frozen counter SFT comparison")
    pairs = {str(s): {} for s in cfg["seeds"]}
    roles = {variant: role for role, variant in role_variants.items()}
    if len(roles) != len(role_variants):
        raise ValueError("A source variant cannot fill two roles")
    initials = set(cfg["rollout_initials"] + cfg["eval_initials"])
    longest = max(len(lm.prefix_ids(row["input"])) for row in prompts + evaluation)
    max_sequence = max([longest + cfg["max_new_tokens"] - 1] + [lm.token_counts(row)[0] for row in evaluation])
    for entry in report["runs"]:
        role = roles.get(entry["variant"])
        seed = str(entry["seed"])
        if role is None or seed not in pairs:
            continue
        run_id = entry["run_id"]
        if not re.fullmatch("[0-9a-f]{32}", run_id) or role in pairs[seed]:
            raise ValueError("Invalid or duplicate source checkpoint identity")
        path = root / "runs" / run_id
        saved = read_run(path)
        meta, result = saved["manifest"]["config"], saved["result"]
        settings = meta["settings"]
        if (saved["status"] != "COMPLETED" or result["result_sha256"] != entry["result_sha256"]
                or meta["kind"] != "data_mixture" or meta["seed"] != entry["seed"] or meta["variant"] != entry["variant"]
                or settings["prompt"] != {"generator": "counter-sft-v1", "codec": lm.CODEC}):
            raise ValueError("Source checkpoint disagrees with frozen comparison")
        dataset = settings["dataset"]
        if initials.intersection(dataset["train_initials"] + dataset["eval_initials"]):
            raise ValueError("Study prompts or evaluation overlap source SFT training/evaluation states")
        if max_sequence > settings["model"]["context_length"]:
            raise ValueError("Generation or evaluation exceeds the source context limit")
        artifacts = result["artifacts"]
        files = {f.relative_to(path).as_posix() for f in (path / "checkpoint").iterdir()}
        if (CHECKPOINT_FILES != files or not CHECKPOINT_FILES.union({"training.json"}) <= artifacts.keys()):
            raise ValueError("Expected exactly the hash-bound local SFT checkpoint files")
        pairs[seed][role] = {"run_id": run_id, "variant": meta["variant"], "result_sha256": result["result_sha256"],
                             "weights_sha256": read_json(path / "training.json")["final_sha256"],
                             "files": {name: artifacts[name] for name in sorted(CHECKPOINT_FILES)}}
    if any(set(pair) != set(role_variants) for pair in pairs.values()):
        raise ValueError("Missing a requested checkpoint role for a source seed")
    return pairs
