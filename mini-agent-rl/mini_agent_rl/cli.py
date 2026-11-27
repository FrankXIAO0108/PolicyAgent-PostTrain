import argparse
import json
from pathlib import Path

from .controller import run


def main():
    parser = argparse.ArgumentParser(description="Mini Agent RL: offline CPU teaching scaffold")
    sub = parser.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("demo", help="Run the real scalar-policy update loop; no LLM/GPU/API")
    demo.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "configs/toy.json")
    demo.add_argument("--output", type=Path, required=True)
    demo.add_argument("--resume", type=Path)
    demo.add_argument("--stop-after", type=int, help="Stop at this absolute update count, after checkpoint commit")
    parity = sub.add_parser("verify-autograd", help="Compare analytic/torch learners on CPU and check resume")
    parity.add_argument("--output", type=Path, required=True)
    lm = sub.add_parser("llm", help="Local-only causal LM sampling/GRPO; no downloads")
    lm.add_argument("--config", type=Path, required=True)
    lm.add_argument("--output", type=Path, required=True)
    lm.add_argument("--sample-only", action="store_true")
    lm.add_argument("--resume", type=Path)
    lm.add_argument("--stop-after", type=int)
    lm.add_argument("--allow-gpu", action="store_true", help="Explicitly authorize configured CUDA execution")
    preflight = sub.add_parser("preflight", help="Read local config/weight headers only; no model execution")
    preflight.add_argument("--config", type=Path, required=True)
    cache = sub.add_parser("verify-cache", help="Tiny CPU three-mode parity + one diagnostic update/mode")
    cache.add_argument("--config", type=Path, required=True)
    cache.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "preflight":
        from .llm.preflight import inspect_local
        config = json.loads(args.config.read_text(encoding="utf-8-sig"))
        print(json.dumps(inspect_local(config), indent=2, ensure_ascii=False))
        return
    if args.command == "verify-cache":
        from .llm.verify_cache import compare
        config = json.loads(args.config.read_text(encoding="utf-8-sig"))
        result = compare(config, args.output)
        print(json.dumps({"status": result["status"], "modes": result["modes"]}, indent=2))
        return
    if args.command == "verify-autograd":
        from .verify_autograd import verify
        print(json.dumps(verify(args.output), indent=2))
        return
    if args.command == "llm":
        from .llm.controller import run as run_lm
        config = json.loads(args.config.read_text(encoding="utf-8-sig"))
        print(json.dumps(run_lm(config, args.output, sample_only=args.sample_only,
                               resume=args.resume, stop_after=args.stop_after, allow_gpu=args.allow_gpu), indent=2))
        return
    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    print(json.dumps(run(config, args.output, resume=args.resume, stop_after=args.stop_after), indent=2))

