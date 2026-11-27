"""Offline environment replay and immutable artifact checks, no agent imports."""
from pathlib import Path

from goalbench.io import read, file_sha, sha
from goalbench_next.contracts import Action


def checksums(root):
    root = Path(root).resolve()
    for name, expected in read(root / "checksums.json").items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or file_sha(path) != expected:
            raise ValueError("Unsafe path or evidence checksum mismatch")


def replay(task, raw, registry):
    if sha(task) != raw["task_sha256"]:
        raise ValueError("Task binding mismatch")
    env = registry.domain(task["domain"]).create(task)
    if env.snapshot() != raw["initial_state"]:
        raise ValueError("Initial environment drift")
    pointers = []
    for i, row in enumerate(raw["trace"]):
        if row["kind"] != "execution":
            continue
        if env.snapshot() != row["before"]:
            raise ValueError("Pre-state mismatch")
        if row["executed"]:
            actual = env.invoke(Action(**row["call"]))
            if actual != row["underlying_result"]:
                raise ValueError("Tool result drift")
        if env.snapshot() != row["after"]:
            raise ValueError("Post-state mismatch")
        pointers.append(f"/trace/{i}")
    if env.snapshot() != raw["final_state"]:
        raise ValueError("Final state drift")
    return {"status": "PASS", "executions": len(pointers), "evidence": pointers,
            "scope": "Environment replay, not model authenticity or human semantic gold"}
