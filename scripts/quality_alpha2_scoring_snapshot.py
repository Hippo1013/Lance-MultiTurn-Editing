#!/usr/bin/env python3
"""Read native task markers and queue PIDs without loading models or worker logs."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys
import time


def read(p): return json.loads(Path(p).read_text())
def alive(pid):
    try:os.kill(int(pid),0);return True
    except (ProcessLookupError,ValueError,TypeError):return False


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--runtime',type=Path,help='Frozen scoring runtime; defaults to stage-plan.json when present')
    args=parser.parse_args();root=args.run.resolve()
    runtime=(args.runtime.resolve() if args.runtime else Path(read(root/'stage-plan.json')['runtime']))
    sys.path.insert(0,str(runtime/'scripts'))
    spec=importlib.util.spec_from_file_location('native_snapshot_source',runtime/'scripts/quality_scoring.py')
    q=importlib.util.module_from_spec(spec);spec.loader.exec_module(q)
    config=read(root/'config-vlm.json');assert Path(config['run']).resolve()==root
    manifest=read(root/'manifest.json');native=q.status(config)
    kinds={};now=time.time()
    for kind in ['vlm','metrics']:
        tasks=[t for t in manifest['tasks'] if kind in q.kinds(t)]
        done={t['task'] for t in tasks if q.completed_kind(root/'tasks'/t['task'],kind,t['dataset']) and q.infrastructure_valid(root/'tasks'/t['task'])}
        launch_path=root/f'{kind}-launch.json';launch=read(launch_path) if launch_path.exists() else {}
        pid=launch.get('child_pid');running=alive(pid) if pid else False
        if running:
            try:
                command=Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
                running=all(str(value).encode() in command for value in ['run','--kind',kind,'--config',root/f'config-{kind}.json'])
            except FileNotFoundError:running=False
        state_path=root/f'{kind}-stage.json';state=read(state_path) if state_path.exists() else {}
        active=[];active_age=None
        if running and kind=='vlm' and (root/'admission-state-vlm.json').exists():
            admission=read(root/'admission-state-vlm.json');active=[t for t in admission['active'] if t not in done]
            active_age=now-admission['time']
        elif running and kind=='metrics':
            active=[t['task'] for t in tasks if t['task'] not in done and (root/'tasks'/t['task']/'metrics-started.json').exists() and not (root/'tasks'/t['task']/'error.json').exists()]
        kinds[kind]=dict(completed=len(done),expected=len(tasks),outstanding=len(tasks)-len(done),active=len(active),
            active_tasks=active,active_snapshot_age_seconds=active_age,controller_pid=pid,controller_alive=running,
            stage_state=state.get('state'),exit_code=state.get('exit_code'))
    response_paths=list((root/'tasks').glob('*/*/*/requests/vlm/*/response.json'))
    retained_errors=[dict(task=str(p.parent.relative_to(root/'tasks')),kind=read(p).get('kind'),
        unresolved=str(p.parent.relative_to(root/'tasks')) in native['failed']) for p in (root/'tasks').glob('*/*/*/error.json')]
    by_source={key.split('/')[-1]:value for key,value in native['counts'].items()}
    result=dict(time=now,expected_sessions=len(manifest['tasks']),expected_input_turns=sum(t['turns'] for t in manifest['tasks']),
        native_completed_sessions=sum(v['completed_sessions'] for v in native['counts'].values()),by_source=by_source,kinds=kinds,
        unresolved_tasks=native['failed'],retained_error_files=retained_errors,pending_inputs=native['pending_inputs'],saved_original_native_responses=len(response_paths),
        latest_original_response_time=max((p.stat().st_mtime for p in response_paths),default=None),
        note='Kind counts overlap by source; queue exit is not effective-denominator acceptance.')
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
