"""Versioned prompt components and controlled, paired experiment runs."""

import copy
import itertools
from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

from contracts.provenance import digest
from ._versions import Versions, safe_research_value


@dataclass(frozen=True)
class PromptTemplate:
    version: str
    base: str
    components: Mapping[str, str]

    def __post_init__(self):
        if not isinstance(self.components, Mapping):
            raise ValueError("Prompt components must be a mapping")
        fields = (
            self.version,
            self.base,
            *self.components.keys(),
            *self.components.values(),
        )
        if any(not isinstance(value, str) or not value.strip() for value in fields):
            raise ValueError(
                "Version, base and all prompt components require non-empty text"
            )
        object.__setattr__(self, "components", MappingProxyType(dict(self.components)))
        safe_research_value(self.snapshot())

    def render(self, enabled):
        if not isinstance(enabled, (list, tuple)) or len(set(enabled)) != len(enabled):
            raise ValueError("Expected an ordered list of distinct prompt components")
        if set(enabled) - self.components.keys():
            raise ValueError("Unknown prompt component")
        return "\n\n".join([self.base, *(self.components[key] for key in enabled)])

    def snapshot(self):
        return {
            "version": self.version,
            "base": self.base,
            "components": dict(self.components),
        }


class PromptRegistry:
    def __init__(self, root=None):
        self._versions = Versions(root, "prompts")

    def register(self, template):
        self._versions.put(template.version, template.snapshot())

    def get(self, version):
        return PromptTemplate(**self._versions.get(version))


def component_variants(template, *, max_factors=1):
    """Baseline, single factors, and combinations up to the specified order."""
    names = sorted(template.components)
    if type(max_factors) is not int or max_factors < 1:
        raise ValueError("max_factors must be a positive integer")
    out = {"baseline": []}
    for size in range(1, min(max_factors, len(names)) + 1):
        for combination in itertools.combinations(names, size):
            key = "+".join(combination)
            if key in out:
                raise ValueError(
                    "Ambiguous variant name; use an explicit variants mapping"
                )
            out[key] = list(combination)
    return out


def run_ablation(
    template, variants, controls, runner, *, count_tokens=None, tokenizer_id=None
):
    """runner(rendered_prompt, fresh_controls) returns the experiment result.

    The controls describe caller-bound versions and the initial environment.
    An external runner must instantiate its model/tools/environment from them.
    """
    required = {
        "model",
        "dataset",
        "tools",
        "environment",
        "sampling",
        "evaluation",
        "seed",
    }
    if not isinstance(controls, dict) or required - controls.keys():
        raise ValueError("Missing required prompt-ablation controls")
    if any(controls[k] is None for k in required) or type(controls["seed"]) is not int:
        raise ValueError("Controls must be specified and seed must be an integer")
    if not variants or any(not isinstance(k, str) or not k.strip() for k in variants):
        raise ValueError("Supply named prompt variants")
    if (
        (count_tokens is None) != (tokenizer_id is None)
        or tokenizer_id is not None
        and (not isinstance(tokenizer_id, str) or not tokenizer_id.strip())
    ):
        raise ValueError(
            "Provide a token counter and its tokenizer identifier together"
        )
    # Validate the entire batch before dispatching the first run.
    locked = copy.deepcopy(controls)
    safe_research_value(locked)
    control_hash = digest(locked)
    template_hash = digest(template.snapshot())
    jobs = []
    for name, enabled in variants.items():
        prompt = template.render(enabled)
        tokens = count_tokens(prompt) if count_tokens is not None else None
        if count_tokens is not None and (type(tokens) is not int or tokens < 1):
            raise ValueError("Tokenizer returned an invalid length")
        jobs.append(
            {
                "variant": name,
                "enabled": list(enabled),
                "template_version": template.version,
                "template_sha256": template_hash,
                "prompt": prompt,
                "prompt_sha256": digest(prompt),
                "tokenizer_id": tokenizer_id,
                "prompt_tokens": tokens,
                "controls_sha256": control_hash,
            }
        )
    for job in jobs:
        job["controls"] = copy.deepcopy(locked)
        job["result"] = runner(job["prompt"], copy.deepcopy(locked))
        safe_research_value(job["result"])
    return jobs


def ablation_table(runs):
    """Return flat rows for the tracker's CSV/Markdown writers.

    A runner may return a metrics dictionary or {'metrics': {...}}. For metric
    objects use their 'value' field, retaining coverage in the original result.
    """
    if len({job["controls_sha256"] for job in runs}) > 1:
        raise ValueError("Cannot pool prompt variants with differing control bindings")
    output = []
    for job in runs:
        result = job["result"]
        metrics = result.get("metrics", result)
        row = {
            key: job[key]
            for key in ("variant", "prompt_tokens", "controls_sha256", "prompt_sha256")
        }
        for key, value in metrics.items():
            if key in row:
                raise ValueError(f"Metric collides with prompt metadata: {key}")
            if isinstance(value, dict) and "value" in value:
                value = value["value"]
            if value is None or type(value) in (bool, int, float):
                row[key] = value
        output.append(row)
    return output
