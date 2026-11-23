"""Command-line entry point for FailPoint-X."""
import argparse
import json
import subprocess
from pathlib import Path

from .run import run
from .score import score


def main():
    parser = argparse.ArgumentParser(prog="python -m failpoint_x")
    commands = parser.add_subparsers(dest="command", required=True)
    report = commands.add_parser("score", help="validate and score one policy on both frozen tracks")
    report.add_argument("--recovery", type=Path, nargs="+", required=True, help="native recovery result JSONL files")
    report.add_argument("--nominal", type=Path, nargs="+", required=True, help="native nominal result JSONL files")
    evaluate = commands.add_parser("run", help="launch original recovery and nominal simulator clients")
    evaluate.add_argument("--harness", type=Path, default=Path(__file__).resolve().parents[1] / "eval",
                          help="simulation client directory (default: the bundled eval directory)")
    evaluate.add_argument("--liberox", type=Path, required=True, help="LIBERO-X checkout containing libero/libero_x")
    evaluate.add_argument("--output", type=Path, required=True)
    evaluate.add_argument("--tag", required=True, help="policy identifier for this run")
    evaluate.add_argument("--track", choices=["both", "recovery", "nominal"], default="both")
    evaluate.add_argument("--host", default="127.0.0.1")
    evaluate.add_argument("--port", type=int, default=8000)
    evaluate.add_argument("--shard", type=int, default=0)
    evaluate.add_argument("--num-shards", type=int, default=1)
    evaluate.add_argument("--dry-run", action="store_true", help="print commands without loading or running a simulator")
    args = parser.parse_args()
    try:
        if args.command == "score":
            print(json.dumps(score(args.recovery, args.nominal), indent=2, allow_nan=False))
        else:
            run(args)
    except (ValueError, OSError, KeyError, subprocess.CalledProcessError) as exc:
        parser.exit(2, f"FailPoint-X: {exc}\n")


if __name__ == "__main__":
    main()
