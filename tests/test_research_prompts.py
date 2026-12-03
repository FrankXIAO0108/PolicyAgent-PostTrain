import pytest

from research_infra.prompts import (
    PromptRegistry,
    PromptTemplate,
    ablation_table,
    component_variants,
    run_ablation,
)


def controls():
    return {
        "model": "mock@1",
        "dataset": ["t1", "t2"],
        "tools": ["lookup"],
        "environment": {"n": 0},
        "sampling": {"temperature": 0},
        "evaluation": "gold@1",
        "seed": 2,
    }


def test_component_assembly_versions_and_controls(tmp_path):
    parts = {"verify": "Verify.", "plan": "Plan."}
    template = PromptTemplate("mock@v1", "Act.", parts)
    parts["plan"] = "changed"
    registry = PromptRegistry(tmp_path)
    registry.register(template)
    with pytest.raises(FileExistsError):
        registry.register(PromptTemplate("mock@v1", "Different.", {}))
    loaded = PromptRegistry(tmp_path).get("mock@v1")
    variants = component_variants(loaded, max_factors=2)
    assert variants == {
        "baseline": [],
        "plan": ["plan"],
        "verify": ["verify"],
        "plan+verify": ["plan", "verify"],
    }
    original = controls()

    def run(prompt, config):
        assert config["environment"] == {"n": 0}
        config["environment"]["n"] += 1
        return {"metrics": {"success": {"value": int("Verify." in prompt)}}}

    result = run_ablation(
        loaded,
        variants,
        original,
        run,
        count_tokens=lambda text: len(text.encode("utf-8")),
        tokenizer_id="fixture-utf8-bytes",
    )
    assert original == controls() and all(x["controls"] == original for x in result)
    assert result[-1]["prompt"] == "Act.\n\nPlan.\n\nVerify."
    assert [r["prompt_tokens"] for r in result] == [4, 11, 13, 20]
    assert len({r["controls_sha256"] for r in result}) == 1
    assert len({r["prompt_sha256"] for r in result}) == 4
    assert [r["success"] for r in ablation_table(result)] == [0, 0, 1, 1]


def test_preflight_before_execution_and_missing_token_evidence():
    calls = []
    template = PromptTemplate("v1", "go", {"verify": "stop"})
    with pytest.raises(ValueError, match="Unknown"):
        run_ablation(
            template,
            {"ok": [], "bad": ["missing"]},
            controls(),
            lambda *args: calls.append(args),
        )
    assert not calls
    with pytest.raises(ValueError, match="controls"):
        run_ablation(template, {"ok": []}, {}, lambda *args: calls.append(args))
    result = run_ablation(template, {"ok": []}, controls(), lambda *_: {})
    assert result[0]["prompt_tokens"] is None
    assert result[0]["tokenizer_id"] is None
    with pytest.raises(ValueError, match="differing"):
        ablation_table([result[0], {**result[0], "controls_sha256": "X"}])


def test_unpersisted_prompts_and_controls_also_reject_credentials():
    with pytest.raises(ValueError, match="Credential"):
        PromptTemplate("test", "Bearer secret-value", {})
    with pytest.raises(ValueError, match="reasoning"):
        run_ablation(
            PromptTemplate("v1", "go", {}),
            {"base": []},
            {**controls(), "agent_thought": "private"},
            lambda *_: {},
        )
