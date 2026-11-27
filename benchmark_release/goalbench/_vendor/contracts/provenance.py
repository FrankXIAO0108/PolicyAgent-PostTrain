"""Run identity and source binding; no agent/training imports."""
import hashlib
import json
from pathlib import Path
import subprocess
from goalbench._vendor.contracts.json_io import canonical

ROOT = Path(__file__).resolve().parents[1]
PIN = "58e5e1ace69302e6982d27014569c03e0ffccdd2"


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def save(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)


def git(root, *args):
    return subprocess.check_output(["git", "-c", f"safe.directory={root.as_posix()}",
                                    "-C", str(root), *args], text=True).strip()


def provenance(config, *, scope="all"):
    import tau2
    from tau2.domains.retail.utils import RETAIL_POLICY_PATH
    upstream = Path(tau2.__file__).resolve().parents[2]
    commit = git(upstream, "rev-parse", "HEAD")
    if commit != PIN:
        raise ValueError("Upstream commit mismatch")
    # Bind actual working source as well as HEAD; dirty work is not silently called frozen code.
    packages = {"all": ("src", "agent", "evaluation", "posttrain", "contracts"),
                "agent": ("agent", "contracts")}[scope]
    paths = sorted(p for package in packages
                   for p in (ROOT / package).rglob("*.py"))
    paths += sorted((upstream / "src/tau2/domains/retail").glob("*.py"))
    paths += [Path(RETAIL_POLICY_PATH)]
    return {"project_commit": git(ROOT, "rev-parse", "HEAD"), "upstream_commit": commit,
            "source_scope": scope,
            "working_tree_status": git(ROOT, "status", "--short"),
            "config": config, "config_sha256": digest(config),
            "sources_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}}


