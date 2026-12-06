#!/usr/bin/env python3
"""Resume existing r7 production after a local reboot; never launch generation."""
import argparse
import ast
import concurrent.futures as cf
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import time

HERE = Path(__file__).resolve().parent
BASE = HERE / 'local_intervention_workflow.py'
SPEED = '/home/chs/exp0_attention/Lance-infer-on-EdiVal/outputs/intervention_engineering/local_speed_20261020_v1'


def effects_tail(source):
    tree = ast.parse(source)
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'main')
    index = next(i for i, n in enumerate(main.body)
                 if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
                 and isinstance(n.value.func, ast.Name) and n.value.func.id == 'status'
                 and n.value.args and isinstance(n.value.args[0], ast.Constant)
                 and n.value.args[0].value == 'generation_validation')
    body = ast.Module(body=main.body[index:], type_ignores=[])
    assert not any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                   and n.func.id in ('main', 'generation') for n in ast.walk(body))
    return compile(ast.fix_missing_locations(body), str(BASE) + ':effects_tail', 'exec')


def allowed_full(value, host):
    if not value:
        return False
    if value.get('status') == 'passed':
        return True
    # Preserve the original resource-only error when its audit overlaps the return worker.
    if host == 0 and value.get('status') == 'failed' and value.get('resource_error') and not value.get('error'):
        return True
    raise RuntimeError(f'Original full phase did not pass on host {host}: {value}')


def run(run_dir):
    run_dir = run_dir.resolve()
    assert run_dir.is_dir() and str(run_dir).startswith(('/tmp/', '/private/tmp/'))
    with (run_dir / 'controller.pid').open('x') as f:
        f.write(str(os.getpid()))
    spec = importlib.util.spec_from_file_location('workflow', BASE)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.state = run_dir / 'workflow_state.json'
    original_get = m.get
    last_notice = {}

    def read_retry(operation):
        while True:
            try:
                return operation()
            except (RuntimeError, subprocess.TimeoutExpired) as exc:
                message = str(exc)
                transport = isinstance(exc, subprocess.TimeoutExpired) or any(
                    s in message.lower() for s in ('connection closed', 'connection reset', 'connection refused',
                    'connection timed out', 'operation timed out', 'no route to host', 'broken pipe',
                    'could not resolve hostname', 'network is unreachable'))
                if not transport:
                    raise
                now = time.time()
                if now - last_notice.get('transport', 0) >= 300:
                    print(json.dumps(dict(event='read_transport_wait',time=now)), flush=True)
                    last_notice['transport'] = now
                time.sleep(20)

    def get(host, path):
        return read_retry(lambda: original_get(host, path))

    m.get = get  # Only idempotent reads retry. Every mutation retains first-attempt failure semantics.
    controls = get(0, m.G + '/workflow/control_paths.json')
    m.tokens.update({int(k): v for k, v in controls['tokens'].items()})
    current = get(0, m.G + '/workflow/controller_state.json')
    assert current['stage'] == 'full_generation', current
    for h in range(2):
        read_retry(lambda h=h: m.py(h, f'''from pathlib import Path
from lance_mice.global_intervention import runtime_identity
runtime_identity(Path({m.G!r}),Path({m.R!r}))
assert Path({m.tokens[h]!r}).is_file()
print('source_binding_and_token_path_passed')''', timeout=600))
    binding = dict(status='resumed_waiting_existing_generation',time=time.time(),local_pid=os.getpid(),
        local_run_dir=str(run_dir),source={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (BASE,Path(__file__).resolve())},runtime=m.R,
        prior_control_directory='/tmp/umm-local-intervention.ZdRrAg',
        cause='Local Mac reboot at 2026-10-20 13:49:03 Asia/Shanghai; remote workers continued',
        generation_launches=0,first_evidence_replaced=0)
    m.put(0,m.G+'/workflow/local_recovery_20261020_1402.json',binding)
    (run_dir/'recovery.json').write_text(json.dumps(binding,ensure_ascii=False,indent=2))
    m.status('full_generation',local_controller=str(Path(__file__).resolve()),local_run_dir=str(run_dir),
             local_pid=os.getpid(),handoff_gate='both original full receipts, return completion, queue done24024, burns loaded')
    while True:
        with cf.ThreadPoolExecutor(3) as pool:
            futures=[pool.submit(get,h,m.G+f'/workflow/full_a800_{h}.json') for h in range(2)]
            futures.append(pool.submit(get,0,SPEED+'/production_return.completed.json'))
            values=[f.result() for f in futures]
        ready=[allowed_full(values[h],h) for h in range(2)]
        returned=values[2]
        if returned and returned.get('status') != 'passed':
            raise RuntimeError('Return lifecycle failed: '+json.dumps(returned))
        counts=json.loads(read_retry(lambda:m.py(0,f'''import sqlite3,json
with sqlite3.connect('file:'+{m.G!r}+'/scheduler/queue.sqlite?mode=ro',uri=True) as d:
 print(json.dumps(dict(d.execute('select state,count(*) from tasks group by state'))))''')))
        if set(counts)-{'done','pending','running'}:
            raise RuntimeError('Unexpected queue states: '+json.dumps(counts))
        if all(ready) and returned:
            assert counts == {'done':24024}, counts
            resources=[json.loads(read_retry(lambda h=h:m.remote(h,m.ENV+f'{m.PY} -B {m.R}/scripts/run_local_lifecycle.py resources --root {m.G} --host a800_{h}'))) for h in range(2)]
            m.put(0,m.G+'/workflow/full_generation_handoff_validation.json',dict(status='passed',
                counts=counts,original_full_receipts=values[:2],return_worker=returned,resources=resources,time=time.time()))
            break
        if time.time()-last_notice.get('progress',0)>=300:
            print(json.dumps(dict(event='existing_generation_wait',counts=counts,
                original_full_ready=ready,return_ready=bool(returned),time=time.time())),flush=True)
            last_notice['progress']=time.time()
        time.sleep(20)
    exec(effects_tail(BASE.read_text()),m.__dict__)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--run-dir',type=Path,required=True)
    args=parser.parse_args()
    try:
        run(args.run_dir)
    except BaseException as exc:
        value=dict(stage='failed',error=f'{type(exc).__name__}: {exc}',time=time.time())
        (args.run_dir/'workflow_state.json').write_text(json.dumps(value))
        print(json.dumps(value),flush=True)
        raise
