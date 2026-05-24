import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from acs_results_export.config import load_config
from acs_results_export.exporter import export_results


def parse_args():
    parser = argparse.ArgumentParser(
        description="Export ACS numerical results to CSV without figures or LaTeX."
    )
    parser.add_argument(
        "--config",
        default="configs/acs_results_export.json",
        help="Path to the JSON config file."
    )
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(REPO_ROOT / args.config)
    export_results(cfg, REPO_ROOT)


if __name__ == "__main__":
    main()
