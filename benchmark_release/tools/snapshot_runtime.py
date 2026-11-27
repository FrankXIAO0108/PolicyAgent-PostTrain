"""Explicit allowlist snapshot for standalone publication; never copy workspace data."""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent
ALLOW = {
    "agent": ["runtime.py", "aftersales.py", "stateful.py", "write_contract.py", "tool_response.py",
              "reliability.py", "local_backend.py", "api_backend.py"],
    "contracts": ["provenance.py", "json_io.py", "request_ledger.py"],
}


def main():
    dest = ROOT / "goalbench/_vendor"
    dest.mkdir(exist_ok=True)
    (dest / "__init__.py").write_text('"""Auditable project runtime snapshot; no training dependencies."""\n', encoding="utf-8")
    origins = {}
    for package, files in ALLOW.items():
        folder = dest / package
        folder.mkdir(exist_ok=True)
        (folder / "__init__.py").write_text("", encoding="utf-8")
        for name in files:
            source = PROJECT / package / name
            original = source.read_bytes()
            text = original.decode("utf-8-sig")
            for namespace in ALLOW:
                text = text.replace("from " + namespace + ".", "from goalbench._vendor." + namespace + ".")
            target = folder / name
            # Vendored unchanged logic, only import namespaces rewritten.
            target.write_text(text, encoding="utf-8")
            origins[target.relative_to(ROOT).as_posix()] = {
                "source": source.relative_to(PROJECT).as_posix(),
                "source_sha256": hashlib.sha256(original).hexdigest(),
                "export_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
                "transform": "import namespace only", "license": "owner-owned candidate MIT; publication approval pending"}
    (ROOT / "RUNTIME_ORIGINS.json").write_text(json.dumps(origins, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
