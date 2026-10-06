"""Stable SFT entry point delegating to the existing, evidence-bound trainer."""


def main():
    from src.training.run_teacher_sft import main as run
    return run()


if __name__ == "__main__":
    main()
