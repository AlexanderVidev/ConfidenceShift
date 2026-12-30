"""Replay the experiment with cached scores, or regenerate them from source."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh", action="store_true", help="Download datasets and model, replacing cached logits")
    parser.add_argument("--plots", action="store_true", help="Render all seven figures")
    args = parser.parse_args()
    stages = ["load_data", "inference"] if args.fresh else []
    stages += ["metrics", "calibration", "abstention", "length_analysis", "statistical_analysis"]
    if args.plots:
        stages.append("plots")
    for stage in stages:
        subprocess.run([sys.executable, ROOT / "src" / f"{stage}.py"], check=True, cwd=ROOT)
