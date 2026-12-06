#!/usr/bin/env python3
"""Verify original baseline/runtime bytes against the prior frozen audit."""
import argparse
import hashlib
import json
from pathlib import Path
import time


def digest(path):
    result=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024**2),b''):result.update(chunk)
    return result.hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference-plan',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    plan=json.loads(args.reference_plan.read_text())
    start=time.time();counts={};mismatches=[]
    for group in ('baseline_files','frozen_files'):
        counts[group]=len(plan[group])
        for filename,expected in plan[group].items():
            if digest(filename)!=expected:mismatches.append(filename)
    result=dict(status='passed' if not mismatches else 'failed',reference_plan=str(args.reference_plan),
        reference_plan_sha256=digest(args.reference_plan),script_sha256=digest(Path(__file__)),
        counts=counts,mismatches=mismatches,started_unix=start,seconds=time.time()-start)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))
    if mismatches:raise SystemExit(1)


if __name__=='__main__':main()
