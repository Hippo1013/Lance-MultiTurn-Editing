#!/usr/bin/env python3
"""exp1 Lance runs: prepare | configure-vlm | launch | run | prefetch | status | validate.

See docs/exp1-lance-run.md for the operating procedure and acceptance.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lance_mice.exp1 import runner  # noqa: E402
from lance_mice.exp1.data import DEFAULT_GROUPS, MANIFEST, MANIFEST_SHA256  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    commands = {}
    for name in ("prepare", "configure-vlm", "launch", "run", "prefetch", "status", "validate"):
        commands[name] = sub.add_parser(name)
        commands[name].add_argument("--output", type=Path, required=True)
    p = commands["prepare"]
    p.add_argument("--groups", nargs="+", default=list(DEFAULT_GROUPS))
    p.add_argument("--gpus", nargs="+", type=int, default=[0, 1, 2, 3, 4, 5, 6])
    p.add_argument("--manifest", type=Path, default=MANIFEST)
    p.add_argument("--manifest-sha256", default=MANIFEST_SHA256)
    p.add_argument("--model", type=Path, default=runner.MODEL)
    p.add_argument("--vlm-store", type=Path, default=runner.VLM_STORE)
    p.add_argument("--api-key-file", type=Path)
    p.add_argument("--vlm-provider", choices=runner.API_KEY_FILES, default=runner.DEFAULT_VLM_PROVIDER)
    p.add_argument("--sessions", nargs="*", help="smoke tests only: subset of session IDs")
    p.add_argument("--subset", type=Path, help="formal subset file with parent manifest identity and session IDs")
    p.add_argument("--subset-sha256", help="expected SHA-256 of the subset file")
    p.add_argument("--reuse-from", type=Path, help="stopped parent run supplying saved results for the subset")
    p.add_argument("--max-turns", type=int, help="smoke tests only: cap turns per session")
    p = commands["configure-vlm"]
    p.add_argument("--vlm-provider", choices=runner.API_KEY_FILES, required=True)
    p.add_argument("--api-key-file", type=Path)
    p.add_argument("--accept-source-change", action="store_true")
    for name in ("launch", "run", "prefetch"):
        q = commands[name]
        q.add_argument("--accept-source-change", action="store_true")
        q.add_argument("--retry-paused", action="store_true", help="re-request VLM inputs whose result is paused")
        q.add_argument("--retry-failed", action="store_true", help="retry units with a failed-turn marker")
        q.add_argument("--max-active", type=int, default=24, help="open units per worker")
        q.add_argument("--vlm-concurrency", type=int, default=16, help="concurrent API requests per worker")
        q.add_argument("--vlm-request-interval", type=float, default=0,
                       help="minimum seconds between API request starts across the run (0 disables pacing)")
    commands["run"].add_argument("--worker", type=int, required=True)
    commands["launch"].add_argument("--workers", nargs="*", type=int)
    commands["launch"].add_argument("--tmux-session")
    commands["status"].add_argument("--by-source", action="store_true")
    commands["validate"].add_argument("--partial", action="store_true")
    args = parser.parse_args()
    interval = getattr(args, "vlm_request_interval", 0)
    if not math.isfinite(interval) or interval < 0:
        parser.error("--vlm-request-interval must be finite and nonnegative")
    if args.command == "prepare":
        if bool(args.subset) != bool(args.subset_sha256):
            parser.error("--subset and --subset-sha256 must be used together")
        if args.subset and (args.sessions is not None or args.max_turns is not None):
            parser.error("--subset cannot be combined with smoke-test filters")
        if args.reuse_from and not args.subset:
            parser.error("--reuse-from requires a formal --subset")
        runner.prepare(args)
    elif args.command == "configure-vlm":
        runner.configure_vlm(args)
    elif args.command == "launch":
        runner.launch(args)
    elif args.command == "run":
        return runner.run_worker(args)
    elif args.command == "prefetch":
        runner.prefetch(args)
    elif args.command == "status":
        runner.status(args)
    elif args.command == "validate":
        return runner.validate(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
