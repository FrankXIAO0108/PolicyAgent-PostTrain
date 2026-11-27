"""Create a reviewable archive using an allowlist and conservative content scan."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import zipfile

ROOT = Path(__file__).resolve().parents[1]
ALLOW_DIRS = {"goalbench", "goalbench_next", "examples", "modular_data", "tests", "tools", "data", "schemas", "configs", "licenses", ".github", "evidence"}
ALLOW_SUFFIX = {".py", ".json", ".jsonl", ".md", ".toml", ".txt", ".yml", ".cff", ".sqlite3"}
TOP = {"LICENSE", "README.md", "SPECIFICATION.md", "DATASET_CARD.md", "LIMITATIONS.md", "RESULTS.md",
       "CONTRIBUTING.md", "THIRD_PARTY_NOTICES.md", "CITATION.cff", "CHANGELOG.md", "RELEASE_PREPARATION.md",
       "RUNTIME_ORIGINS.json", "requirements-observed.txt", "references.json", "validation.json",
       "pyproject.toml", "REPRODUCTION.md", "EXPERIMENTS.md", "ADVERSARIAL_REVIEW.md", "MODULAR_SPECIFICATION.md", "MODULAR_REPORT.md"}


def scan(paths, root):
    findings = []
    keys = re.compile(rb"\bsk-[A-Za-z0-9_-]{16,}|Bearer [A-Za-z0-9._-]{16,}")
    absolute = re.compile(rb"[A-Z]:[\\/]|/" + rb"Users/|/" + rb"home/[^ /]+/")
    for path in paths:
        raw = path.read_bytes()
        name = path.relative_to(root).as_posix()
        if keys.search(raw):
            findings.append({"file": name, "kind": "credential_like_value"})
        if absolute.search(raw):
            findings.append({"file": name, "kind": "local_absolute_path"})
        if path.suffix.lower() in {".safetensors", ".bin", ".pt", ".pth", ".env"}:
            findings.append({"file": name, "kind": "forbidden_asset"})
    return findings


def export(destination):
    destination = Path(destination).resolve()
    if destination.exists() or destination.with_suffix(".zip").exists():
        raise ValueError("Export destination must be new")
    paths = []
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file() or "__pycache__" in path.parts or path.is_symlink():
            continue
        rel = path.relative_to(ROOT)
        if (len(rel.parts) == 1 and rel.name in TOP) or (rel.parts[0] in ALLOW_DIRS and (path.suffix in ALLOW_SUFFIX or rel.name == "LICENSE")):
            paths.append(path)
    missing = [name for name in TOP if not (ROOT / name).is_file()]
    if missing:
        raise ValueError("Missing release files: " + ", ".join(sorted(missing)))
    findings = scan(paths, ROOT)
    if findings:
        raise ValueError("Leakage scan blocked export: " + json.dumps(findings))
    destination.mkdir(parents=True)
    inventory = {}
    for source in paths:
        name = source.relative_to(ROOT)
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        inventory[name.as_posix()] = {"sha256": hashlib.sha256(target.read_bytes()).hexdigest(), "bytes": target.stat().st_size}
    (destination / "FILELIST.json").write_text(json.dumps(inventory, indent=2), encoding="utf-8")
    (destination / "LEAKAGE_SCAN.json").write_text(json.dumps({"status": "PASS", "scanned_files": len(paths), "findings": findings,
        "scope": "Allowlist, key-shaped values, local absolute paths, model/private asset extensions; manual ownership review pending",
        "public_exposure_timestamp": None}, indent=2), encoding="utf-8")
    archive = destination.with_suffix(".zip")
    with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(destination.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(destination).as_posix())
    return {"archive": archive.name, "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(), "files": len(inventory) + 2}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    print(json.dumps(export(args.output), indent=2))
