"""Command-line entry point for FailPoint-X."""
import argparse
import json
import subprocess
from pathlib import Path

from .protocol import BUNDLED_KIT
from .run import run
from .score import score


def main():
    parser = argparse.ArgumentParser(prog="failpoint-x")
    commands = parser.add_subparsers(dest="command", required=True)
    report = commands.add_parser("score", help="validate and score one or both tracks")
    report.add_argument("--recovery", type=Path, nargs="+", help="recovery result JSONL files")
    report.add_argument("--nominal", type=Path, nargs="+", help="nominal result JSONL files")
    evaluate = commands.add_parser("run", help="launch the pinned simulation clients")
    evaluate.add_argument("--harness", type=Path, default=BUNDLED_KIT,
                          help="eval/ folder from the original kit (default: bundled clients)")
    evaluate.add_argument("--liberox", type=Path, required=True, help="LIBERO-X checkout containing libero/libero_x")
    evaluate.add_argument("--output", type=Path, required=True)
    evaluate.add_argument("--tag", required=True, help="policy identifier for this run")
    evaluate.add_argument("--track", choices=["both", "recovery", "nominal"], default="both")
    evaluate.add_argument("--host", default="127.0.0.1")
    evaluate.add_argument("--port", type=int, default=8000)
    evaluate.add_argument("--shard", type=int, default=0)
    evaluate.add_argument("--num-shards", type=int, default=1)
    preview = evaluate.add_mutually_exclusive_group()
    preview.add_argument("--dry-run", action="store_true", help="print commands without checking files")
    preview.add_argument("--check", action="store_true", help="check evaluator and task files without simulation")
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
