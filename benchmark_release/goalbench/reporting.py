"""Per-system, per-metric counts; bootstrap task clusters, not individual samples."""
from collections import Counter, defaultdict
import random


def summarize(rows):
    systems = {}
    for system in sorted({r["system"] for r in rows}):
        subset = [r for r in rows if r["system"] == system]
        metrics = {}
        for check in subset[0]["checks"]:
            counts = Counter(r["checks"][check]["status"] for r in subset)
            resolved = counts["PASS"] + counts["FAIL"]
            applicable = len(subset) - counts["NOT_APPLICABLE"]
            clusters = defaultdict(list)
            for row in subset:
                if row["checks"][check]["status"] != "NOT_APPLICABLE":
                    clusters[row["task_id"]].append(int(row["checks"][check]["status"] == "PASS"))
            means = [sum(v) / len(v) for v in clusters.values()]
            interval = None
            if len(means) > 1:
                rng = random.Random(20261005)
                draws = sorted(sum(rng.choice(means) for _ in means) / len(means) for _ in range(2000))
                interval = [draws[49], draws[1949]]
            metrics[check] = {"counts": dict(counts), "planned": len(subset), "applicable": applicable,
                              "resolved": resolved, "resolved_pass_fraction": counts["PASS"] / resolved if resolved else None,
                              "all_applicable_pass_fraction": counts["PASS"] / applicable if applicable else None,
                              "task_mean_pass_fraction": sum(means) / len(means) if means else None,
                              "task_cluster_bootstrap_95_ci": interval, "distinct_task_clusters": len(clusters)}
        costs = [r.get("cost", {}) for r in subset]
        totals = {key: sum(c[key] for c in costs) if all(isinstance(c.get(key), (int, float)) for c in costs) else None
                  for key in ("model_calls", "tokens", "all_tool_calls", "elapsed_seconds", "repeated_proposals")}
        systems[system] = {"episodes": len(subset), "distinct_tasks": len({r["task_id"] for r in subset}),
                           "metrics": metrics, "cost_totals": totals}
    return {"scope": "PROJECT_EXTENSION_NOT_OFFICIAL_TAU2", "human_gold": False,
            "modes": sorted({r["mode"] for r in rows}), "systems": systems,
            "ci_note": "Task-cluster bootstrap descriptive only; tiny provisional dev set, no population claim"}
