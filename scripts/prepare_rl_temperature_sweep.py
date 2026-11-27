"""Create immutable matched-seed temperature configs; never launch inference."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path

from src.training.rollout_diagnostics import validate_sampling_request


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def invariant(config):
    c = deepcopy(config)
    c.pop("seed")
    c["grpo"].pop("temperature")
    c["sampling"].pop("temperature")
    return hashlib.sha256(
        json.dumps(c, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def main():
    spec_path = Path("configs/rl_temperature_sweep_20261108.json")
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    base_path = Path(spec["base_config"])
    base = json.loads(base_path.read_text(encoding="utf-8"))
    assert base["execution_mode"] == "ROLLOUT_DIAGNOSTIC"
    assert base["data"]["task_ids"] == spec["task_ids"]
    folder = Path(spec["output_config_dir"])
    folder.mkdir(exist_ok=False)
    schedule = []
    # Interleave temperatures within matched-seed blocks; never reuse completions.
    orders = [[0.6, 0.8, 1.0], [0.8, 1.0, 0.6], [1.0, 0.6, 0.8], [0.6, 1.0, 0.8]]
    for seed, order in zip(spec["paired_model_seeds"], orders, strict=True):
        for temperature in order:
            config = deepcopy(base)
            config["seed"] = seed
            config["grpo"].update(
                temperature=temperature,
                top_p=spec["top_p"],
                top_k=spec["top_k"],
                max_steps=1,
                num_generations=4,
                max_completion_length=spec["completion_budget"],
            )
            config["sampling"] = {
                "mode": "STOCHASTIC_GROUP_SAMPLING",
                "contract_version": "temperature-comparison-n4-v1",
                "do_sample": True,
                "temperature": temperature,
                "top_p": 1.0,
                "top_k": 0,
            }
            config["claims"]["parameter_update_allowed"] = False
            name = f"t{round(temperature * 10):02d}_seed{seed}.json"
            path = folder / name
            validate_sampling_request(config, spec["completion_budget"], 1)
            path.write_text(
                json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            schedule.append(
                {
                    "run_id": path.stem,
                    "config_path": path.as_posix(),
                    "sha256": sha(path),
                    "temperature": temperature,
                    "seed": seed,
                    "invariant_sha256": invariant(config),
                }
            )
    assert len({r["invariant_sha256"] for r in schedule}) == 1
    (folder / "manifest.json").write_text(
        json.dumps(
            {
                "status": "PREPARED_NOT_RUN",
                "spec_path": spec_path.as_posix(),
                "spec_sha256": sha(spec_path),
                "base_sha256": sha(base_path),
                "expected_rollouts": 48,
                "schedule": schedule,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        "Prepared 12 runs / 48 trajectories; all non-temperature/seed config fields identical"
    )


if __name__ == "__main__":
    main()
