#!/usr/bin/env python3
"""exp1 scoring: init | add-group | prepare | qa-bank | run | status | validate | summarize.

See docs/exp1-scoring.md for the protocol, operating procedure and acceptance.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lance_mice.exp1_scoring import runner, summary  # noqa: E402
from lance_mice.exp1_scoring.common import write_json  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    commands = {}
    for name in ("init", "add-group", "prepare", "qa-bank", "run", "status", "validate", "summarize"):
        commands[name] = sub.add_parser(name)
        commands[name].add_argument("--run", type=Path, required=True)
    p = commands["init"]
    p.add_argument("--groups", nargs="+", default=None, help="Subset of the 14 exp1 groups (default: all)")
    p.add_argument("--sessions", nargs="+", default=None, help="Restrict to these <dataset>/<id> sessions (tests)")
    p.add_argument("--gpu-uuid", default=None, help="GPU for MICE, the detector and Omni/OCCUR metrics")
    p.add_argument("--min-interval", type=float, default=0.0, help="Seconds between judge request starts (run-wide)")
    p.add_argument("--allow-unvalidated-inference", action="store_true",
                   help="Tests only: prepare sessions whose images exist before inference validation passed")
    p = commands["add-group"]
    p.add_argument("--name", required=True, help="e.g. L-vae-a1.2")
    p.add_argument("--model", required=True, choices=["lance", "bagel"])
    p.add_argument("--inference-run", type=Path, required=True, help="Inference run directory holding results/<group>/")
    commands["prepare"].add_argument("--skip-pixel-check", action="store_true")
    commands["qa-bank"].add_argument("--scope", choices=["subset", "all"], default="all",
                                     help="all = every Omni turn of the 200-session selection (formal)")
    p = commands["run"]
    p.add_argument("--judge-workers", type=int, default=8)
    p.add_argument("--mice-workers", type=int, default=2)
    p.add_argument("--metric-workers", type=int, default=1)
    p.add_argument("--datasets", nargs="+")
    p.add_argument("--groups", nargs="+")
    p.add_argument("--stages", nargs="+")
    p.add_argument("--retry-failed", action="store_true")
    commands["validate"].add_argument("--partial", action="store_true")
    args = parser.parse_args()
    if args.command == "init":
        path = args.run / "config.json"
        if path.exists():
            parser.error(f"{path} exists; a run directory is initialised once")
        config = runner.default_config(args.run, args.groups)
        config["metric_gpu_uuid"] = args.gpu_uuid
        config["judge"]["min_interval"] = args.min_interval
        config["sessions_filter"] = args.sessions
        config["require_inference_validation"] = not args.allow_unvalidated_inference
        write_json(path, config)
        print(json.dumps({"config": str(path)}, ensure_ascii=False))
    elif args.command == "add-group":
        print(json.dumps(runner.add_group(args.run, args.name, args.model, args.inference_run), ensure_ascii=False))
    elif args.command == "prepare":
        print(json.dumps(runner.prepare(args.run, verify_pixels=not args.skip_pixel_check), ensure_ascii=False, indent=2))
    elif args.command == "qa-bank":
        print(json.dumps(runner.qa_bank(args.run, args.scope), ensure_ascii=False, indent=2))
    elif args.command == "run":
        result = runner.run(args.run, args.judge_workers, args.mice_workers, args.metric_workers, args.datasets,
                            args.groups, args.stages, args.retry_failed)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        sys.exit(3 if result["fatal_api"] else (4 if result.get("scheduler_errors") else 0))
    elif args.command == "status":
        print(json.dumps(runner.status(args.run), ensure_ascii=False, indent=2))
    elif args.command == "validate":
        result = runner.validate(args.run, args.partial)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        sys.exit(0 if result["status"] in ("passed", "partial") else 1)
    else:
        result = summary.summarize(args.run)
        print(json.dumps({"groups": list(result["groups"]), "unresolved": len(result["unresolved"])}, ensure_ascii=False))


if __name__ == "__main__":
    main()
