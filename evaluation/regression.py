"""Hash-sealed engineering regression and checkpoint-compatible batch execution."""
import json
import hashlib

from tau2.data_model.message import UserMessage

from agent.runtime import Session, digest, extension_environment, provenance, save
from evaluation.aftersales import evaluate
from evaluation.faults import FaultSchedule, environment_config


def freeze(config_path, output):
    config = json.loads(config_path.read_text(encoding="utf-8-sig"))
    receipt = provenance(config)
    receipt["scope"] = "ENGINEERING_REGRESSION_NOT_INDEPENDENT_HOLDOUT"
    receipt["seal_sha256"] = digest(receipt)
    save(output, receipt)
    return receipt["seal_sha256"]


def verify_seal(path, config_path):
    seal = json.loads(path.read_text(encoding="utf-8"))
    claimed = seal.pop("seal_sha256")
    if claimed != digest(seal):
        raise ValueError("Regression seal was changed")
    current = provenance(json.loads(config_path.read_text(encoding="utf-8-sig")))
    for key in ("config_sha256", "sources_sha256", "upstream_commit"):
        if current[key] != seal[key]:
            raise ValueError(f"Frozen regression mismatch: {key}")
    return claimed


def model_batch(protocol, model_config, binding, output, variant="controlled", proposer=None):
    if protocol["scope"] != "PROJECT_EXTENSION_DEVELOPMENT":
        raise ValueError("Only extension development protocol supported here")
    ids = [e["task_id"] for e in protocol["episodes"]]
    if len(set(ids)) != len(ids) or any(not i.startswith("extension:") for i in ids):
        raise ValueError("Unique extension IDs required")
    # Validate every declaration before the first model call; counters remain episode-local.
    tool_names = {tool.name for tool in extension_environment().get_tools()}
    controls = [(environment_config(episode.get("environment", {})),
                 FaultSchedule(episode.get("faults", []), tool_names)) for episode in protocol["episodes"]]
    manifest = provenance(protocol)
    output.mkdir(parents=True, exist_ok=False)
    save(output / "manifest.json", manifest | {"model_config": model_config, "checkpoint_binding": binding,
                                              "variant": variant, "agent": {"model": model_config["model"]},
                                              "task_ids": ids})
    save(output / "lineage.json", {"usage_role": "DEVELOPMENT", "source_split": "UNKNOWN", "task_ids": ids})
    rows = []
    for index, episode in enumerate(protocol["episodes"]):
        environment, faults = controls[index]
        session = Session(extension_environment(status=environment["order_status"]), task_id=episode["task_id"], variant=variant, proposer=proposer,
                          model=model_config["model"], max_steps=protocol["max_steps"],
                          max_same_read=protocol["max_same_read"], journal=output / f"{index}.events.jsonl",
                          reliability_harness=protocol.get("reliability_harness", False),
                          shadow_turns=protocol.get("shadow_turns", False),
                          llm_args={k: model_config[k] for k in ("api_base", "temperature", "seed", "max_tokens", "timeout") if k in model_config})
        reason = "SCRIPTED_USER_STOP"
        try:
            if episode.get("user_policy"):
                from agent.dialogue import run_dialogue
                from evaluation.rule_user import RuleUser
                if episode["user_policy"].get("probe_kind"):
                    from evaluation.goal_probe_user import GoalProbeUser
                    user = GoalProbeUser(episode["user_policy"])
                else:
                    user = RuleUser(episode["user_policy"])
                run_dialogue(session, episode["opening"], user.reply,
                             execute_tool=lambda call: faults.execute(session, call))
                reason = user.stop_reason
                continue_script = False
            else:
                continue_script = True
            # Only public opening/replies enter the session. Expected state remains in the evaluator.
            for text in [episode["opening"], *episode.get("replies", [])] if continue_script else []:
                if text == "/stop" or session.stop_reason:
                    break
                response = session.turn(UserMessage.text(text))
                while response.tool_calls and not session.stop_reason:
                    if len(response.tool_calls) != 1:
                        raise ValueError("Single tool protocol required")
                    result = faults.execute(session, response.tool_calls[0])
                    if session.stop_reason:
                        session.state.messages.append(result)
                        break
                    response = session.turn(result)
        except Exception as exc:
            reason = "RUNTIME_ERROR:" + type(exc).__name__
        record = session.record(reason)
        if "environment" in episode or "faults" in episode:
            record.update(environment_config=environment, fault_schedule=faults.record())
        save(output / f"{index}.episode.json", record)
        result = evaluate(record, episode["expected"])
        result["raw_episode_sha256"] = hashlib.sha256((output / f"{index}.episode.json").read_bytes()).hexdigest()
        save(output / f"{index}.evaluation.json", result)
        from evaluation.admission import admit
        admitted = admit(output / f"{index}.episode.json", output / f"{index}.evaluation.json",
                         output / "manifest.json", output / "lineage.json", output / "badcases.sqlite3", episode["task_id"])
        rows.append({"task_id": episode["task_id"], "review_cases": admitted, **result})
    scope = ("OFFLINE_REPLAY_NOT_NEW_MODEL_EVALUATION" if getattr(proposer, "inference_mode", None) == "RECORDED_REPLAY"
             else "PROJECT_EXTENSION_SCRIPTED_USER_MODEL_RUN")
    summary = {"scope": scope, "variant": variant,
               "model": model_config["model"], "episodes": len(rows),
               "terminal_successes": sum(r["terminal_success"] for r in rows),
               "strict_passes": sum(r["strict_pass"] for r in rows),
               "runtime_errors": sum("ERROR" in r["termination"].get("stop_reason", "") for r in rows),
               "results": rows}
    save(output / "summary.json", summary)
    return summary
