"""Run the common training and evaluation stages using one dataset config."""
import argparse
import shlex
import subprocess
import sys
from pathlib import Path

from .training.config import load


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["train", "evaluate", "classify", "run-dir"])
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume", action="store_true", help="Resume concept training.")
    parser.add_argument("--dry-run", action="store_true", help="Show commands without running them.")
    args = parser.parse_args()
    if args.resume and args.stage != "train":
        parser.error("--resume applies only to train")
    training = load(args.config).training
    run = Path(training.output)
    if args.stage == "run-dir":
        print(run)
        return

    def step(name, *extra):
        return [sys.executable, "-m", "spatial_cbm.training", name, "--config", args.config, *extra]

    if args.stage == "train":
        commands = [step("check"), step("train", *(["--resume"] if args.resume else []))]
    elif args.stage == "evaluate":
        commands = [step("calibrate"), step("evaluate")]
    else:
        head = str(run / "nec")
        # Stream features by default: the largest datasets do not fit in GPU memory.
        commands = [step("export"),
                    [sys.executable, "-m", "spatial_cbm.training.classifier",
                     "--artifact_dir", str(run), "--output_dir", head, "--device", training.device,
                     "--seed", str(training.seed), "--saga_workers", "0", "--n_iters", "1000",
                     "--max_glm_steps", "150", "--lam_max", "0.1", "--epsilon", "0.00001",
                     "--skip_train_eval"],
                    step("classify", "--classifier-dir", head)]
    for cmd in commands:
        print(shlex.join(cmd), flush=True)
        if not args.dry_run:
            subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
