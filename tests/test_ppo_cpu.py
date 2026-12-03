import copy
from pathlib import Path

import pytest

from contracts.json_io import canonical_json_sha256
from research_infra import ppo_cpu as ppo
from research_infra import sft_lm as lm
from research_infra.sft_counter import make_corpus


CHECKPOINT = (Path(__file__).resolve().parents[1] / "experiments/20261130_sft_mixture_cpu/runs"
              / "2b7c178fd89e42e48094bd95fea43e77/checkpoint")
CONFIG = dict(seed=5, rounds=2, batch_size=2, samples_per_prompt=2, update_epochs=2,
              temperature=.25, max_new_tokens=8, learning_rate=.001, clip=.1, value_coefficient=.5)


@pytest.fixture
def setup():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    with lm.cpu_session():
        model = lm.load_checkpoint(CHECKPOINT)
        corpus, _ = make_corpus([1], [2])
        tasks = [{k: corpus[source][0][k] for k in ("split", "task_id", "input", "metadata")}
                 for source in ("up@v1", "down@v1")]
        yield torch, model, ppo.new_critic(model), tasks


def test_real_ppo_matches_independent_sampling_and_joint_adamw(setup):
    torch, actor, critic, tasks = setup
    replica, value_head = copy.deepcopy(actor), copy.deepcopy(critic)
    expected = torch.optim.AdamW([*replica.parameters(), *value_head.parameters()], lr=CONFIG["learning_rate"], weight_decay=0.)
    written = []
    state = torch.get_rng_state().clone()
    rounds = ppo.run_ppo(actor, critic, tasks, on_round=written.append, **CONFIG)
    assert rounds == written and torch.equal(torch.get_rng_state(), state)
    assert all(parameter.grad is not None for parameter in critic.parameters())
    assert rounds[0]["actor_after_sha256"] == rounds[1]["actor_before_sha256"] != rounds[0]["actor_before_sha256"]
    assert rounds[0]["critic_after_sha256"] == rounds[1]["critic_before_sha256"] != rounds[0]["critic_before_sha256"]
    streams = set()
    for group in rounds:
        assert group["optimizer_steps"] == 2 and len(group["rollouts"]) == 4
        assert group["sampled_tokens"] == sum(len(r["generated_ids"]) for r in group["rollouts"])
        with torch.no_grad():
            for row in group["rollouts"]:
                task = next(t for t in tasks if t["task_id"] == row["task_id"])
                prefix = lm.prefix_ids(task["input"])
                source = ["counter-ppo-rollout-v1", CONFIG["seed"], group["round"], group["actor_before_sha256"],
                          task["task_id"], row["member"]]
                sampling_seed = int(canonical_json_sha256(source)[:16], 16) % 2**63
                assert row["sampling_seed"] == sampling_seed and sampling_seed not in streams
                streams.add(sampling_seed)
                generator = torch.Generator(device="cpu").manual_seed(sampling_seed)
                ids = row["generated_ids"]
                assert row["mask"] == [False] * len(prefix) + [True] * len(ids)
                for i, chosen in enumerate(ids):
                    scores = replica(torch.tensor([prefix]), output_hidden_states=True, use_cache=False)
                    dist = (scores.logits[0, -1].double() / CONFIG["temperature"]).log_softmax(-1)
                    assert int(torch.multinomial(dist.exp(), 1, generator=generator)) == chosen
                    assert row["prefix_sha256"][i] == canonical_json_sha256(prefix)
                    assert row["old_logprobs"][i] == pytest.approx(float(dist[chosen]), abs=1e-5)
                    val = value_head(scores.hidden_states[-1][0, -1]).item()
                    assert row["old_values"][i] == pytest.approx(val, abs=1e-5)
                    prefix.append(chosen)
                text, eos = lm.decode_generated(ids)
                delta = {"add +1": 1, "add -1": -1}.get(text, 0) if eos else 0
                success = task["metadata"]["initial"] + delta == task["metadata"]["goal"]
                reward = 1. if success else -1.
                assert row["task_success"] is success
                assert row["token_rewards"] == [0.] * (len(ids) - 1) + [reward]
                assert row["returns"] == [reward] * len(ids)
                assert row["advantages"] == [reward - v for v in row["old_values"]]
        for epoch in group["epochs"]:
            pg, mse = [], []
            for row, pred in zip(group["rollouts"], epoch["predictions"], strict=True):
                ids = torch.tensor([row["prompt_ids"] + row["generated_ids"][:-1]])
                out = replica(ids, attention_mask=torch.ones_like(ids), output_hidden_states=True, use_cache=False)
                begin = len(row["prompt_ids"]) - 1
                lp = (out.logits[0, begin:].double() / CONFIG["temperature"]).log_softmax(-1)
                nv = value_head(out.hidden_states[-1][0, begin:]).squeeze(-1).double()
                ix = torch.tensor(row["generated_ids"])[:, None]
                ratio = (lp.gather(1, ix).squeeze(1) - lp.new_tensor(row["old_logprobs"])).exp()
                assert ratio.detach().tolist() == pytest.approx(pred["ratios"], abs=2e-5, rel=2e-5)
                if epoch["epoch"] == 1:
                    assert pred["ratios"] == pytest.approx([1.] * len(row["generated_ids"]), abs=2e-5)
                a = lp.new_tensor(row["advantages"])
                pg.append(-torch.minimum(a * ratio, a * torch.clamp(ratio, .9, 1.1)))
                mse.append((nv - lp.new_tensor(row["returns"])).square())
            loss = torch.cat(pg).mean() + .5 * torch.cat(mse).mean()
            assert epoch["loss"] == pytest.approx(loss.detach().item(), abs=1e-6)
            assert epoch["actor_gradient_l2"] > 0 and epoch["critic_gradient_l2"] > 0
            expected.zero_grad(set_to_none=True)
            loss.backward()
            expected.step()
    for rebuilt, observed in zip([*replica.parameters(), *value_head.parameters()],
                                 [*actor.parameters(), *critic.parameters()], strict=True):
        torch.testing.assert_close(rebuilt, observed, rtol=1e-4, atol=3e-6)


def test_frozen_control_and_truncation_are_terminal(setup):
    torch, actor, critic, tasks = setup
    before = lm.weights_sha256(actor)
    with torch.no_grad():
        critic.weight.fill_(.01)
    value_before = ppo.critic_sha256(critic)
    records = ppo.run_ppo(actor, critic, tasks, **{**CONFIG, "update": False, "max_new_tokens": 1})
    for r in records:
        assert r["optimizer_steps"] == 0 and r["actor_before_sha256"] == r["actor_after_sha256"] == before
        assert r["critic_before_sha256"] == r["critic_after_sha256"] == value_before
        for sample in r["rollouts"]:
            assert sample["step"]["timestamp"] >= sample["timestamp"]
            assert sample["termination_reason"] in {"MISSING_EOS", "INVALID_COMMAND"}
            assert sample["reward"] == -1 and sample["returns"] == [-1]
            assert sample["final_state"] == sample["initial"]
        for epoch in r["epochs"]:
            assert epoch["actor_gradient_l2"] is epoch["critic_gradient_l2"] is None
            assert epoch["surrogate_clipped_fraction"] == epoch["ratio_outside_clip_fraction"] == 0


def test_critic_bound_checkpoint_and_controls(setup, tmp_path):
    torch, actor, critic, tasks = setup
    path = tmp_path / "value.safetensors"
    original = torch.get_rng_state().clone()
    assert all(not torch.count_nonzero(v) for v in ppo.new_critic(actor).parameters())
    assert torch.equal(torch.get_rng_state(), original)
    with torch.no_grad():
        critic.bias.fill_(.25)
    ppo.save_critic(critic, path, actor_sha256=lm.weights_sha256(actor))
    loaded = ppo.load_critic(actor, path)
    assert ppo.critic_sha256(loaded) == ppo.critic_sha256(critic)
    with pytest.raises(FileExistsError):
        ppo.save_critic(critic, path, actor_sha256=lm.weights_sha256(actor))
    with torch.no_grad():
        next(actor.parameters()).add_(.2)
    with pytest.raises(ValueError, match="different actor"):
        ppo.load_critic(actor, path)
    for changes in ({"temperature": 0}, {"clip": 1}, {"samples_per_prompt": 0}):
        with pytest.raises(ValueError):
            ppo.run_ppo(actor, critic, tasks, **{**CONFIG, **changes})
    with pytest.raises(ValueError, match="without supervised targets"):
        ppo.run_ppo(actor, critic, [{**t, "target": "invalid"} for t in tasks], **CONFIG)
