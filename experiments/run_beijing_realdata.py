import argparse
import os
import sys
from pathlib import Path

# Make the local src/ directory importable when running from the repository root.
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from pced_sqr.config import load_config
from pced_sqr.runner_beijing import run_beijing_experiment


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run the Beijing real-data experiment for PCED-SQR."
    )
    parser.add_argument(
        "--config",
        default="configs/beijing_realdata.json",
        help="Path to the JSON config file.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    run_beijing_experiment(cfg)


if __name__ == "__main__":
    main()
