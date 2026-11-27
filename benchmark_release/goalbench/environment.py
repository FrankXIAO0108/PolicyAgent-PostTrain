"""Real pinned Retail tools; DB fixtures are supplied by this extension."""
from pathlib import Path
import subprocess

from goalbench import PIN
from goalbench.io import file_sha


def binding():
    import tau2
    from tau2.domains.retail.utils import RETAIL_POLICY_PATH
    root = Path(tau2.__file__).resolve().parents[2]
    def git(*args):
        return subprocess.check_output(["git", "-c", f"safe.directory={root.as_posix()}", "-C", str(root), *args], text=True).strip()
    if git("rev-parse", "HEAD") != PIN:
        raise ValueError("Pinned upstream commit required; no automatic upgrade")
    if git("status", "--porcelain", "--untracked-files=no"):
        raise ValueError("Tracked upstream modifications prevent a frozen binding")
    paths = sorted((root / "src/tau2").rglob("*.py")) + [Path(RETAIL_POLICY_PATH)]
    return {"commit": PIN, "sources": {str(p.relative_to(root)).replace("\\", "/"): file_sha(p) for p in paths},
            "policy_sha256": file_sha(RETAIL_POLICY_PATH)}


def make_environment(task):
    from tau2.domains.retail.data_model import RetailDB
    from tau2.domains.retail.environment import get_environment
    env = get_environment()
    env.tools.db = RetailDB.model_validate(task["environment"]["db"])
    return env
