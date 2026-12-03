"""Exercise raw text and nested JSON providers over ephemeral localhost HTTP."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
import runpy
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-report", type=Path, help="record a new receipt at a previously unused path")
    args = parser.parse_args()
    archive = Path(__file__).resolve().parent
    root = archive.parents[1]
    sys.path.insert(0, str(root))
    from research_infra.tracker import read_json, save_json, sha256

    evidence = runpy.run_path(str(root / "tests/test_episode_teacher.py"))["measure"]()
    evidence.update(command="python experiments/20261201_episode_teacher_v1/verify_loopback.py",
                    packages={"httpx": version("httpx")}, sources_sha256={
                        name: sha256(root / name) for name in (
                            "research_infra/episode_teacher.py", "research_infra/http_teacher.py",
                            "tests/test_episode_teacher.py", "experiments/20261201_episode_teacher_v1/verify_loopback.py",
                        )
                    })
    if args.write_report:
        save_json(args.write_report, evidence)
    elif read_json(archive / "transport_check.json") != evidence:
        raise ValueError("Whole-episode teacher smoke differs from the archived evidence")
    print(json.dumps({"episode_feedbacks": evidence["episodes_with_whole_text"], "http_calls": evidence["provider_calls"],
                      "aligned_tokens": evidence["aligned_tokens"]}))


if __name__ == "__main__":
    main()
