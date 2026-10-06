"""Stable GRPO entry point delegating to the existing, evidence-bound trainer."""


def main():
    from src.training.run_retail_agentic_grpo import main as run
    return run()


if __name__ == "__main__":
    main()
