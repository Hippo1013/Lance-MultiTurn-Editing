#!/usr/bin/env python3
"""A100 alpha=2 continuation using a frozen inference runtime and static assignment."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import tempfile
import threading
import time
import urllib.request

ROOT = Path('/home/chs')
BASE_PYTHON = ROOT / 'envs/quality-judge/bin/python'
VLM_PYTHON = ROOT / 'envs/quality-judge-sm80/bin/python'
MODEL = 'Qwen/Qwen3.8-Flash-Next-FP8'


def read(path): return json.loads(path.read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_suffix(path.suffix + '.part')
    staged.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    staged.replace(path)


def stop(process):
    if process is None: return
    try: os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError: return
    until = time.monotonic() + 30
    while time.monotonic() < until:
        process.poll()
        try: os.killpg(process.pid, 0)
        except ProcessLookupError: break
        time.sleep(.5)
    else:
        try: os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError: pass
    process.wait(timeout=10)


def counts(output):
    paths = [p for p in (output / 'results').glob('*/*/turn_*.png') if p.stem != 'turn_0_input']
    return dict(png=len(paths), pairs=sum(p.with_suffix('.json').is_file() for p in paths))


def telemetry(job, output, finished):
    while not finished.wait(10):
        try:
            gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,memory.used,utilization.gpu', '--format=csv,noheader'], text=True)
            value = dict(time=time.time(), **counts(output), gpus=gpu)
            with (job / 'resources.jsonl').open('a') as stream: stream.write(json.dumps(value) + '\n')
            write(job / 'progress.json', value)
        except Exception: pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--port', type=int, default=38592)
    parser.add_argument('--runtime', type=Path, required=True)
    parser.add_argument('--assignment', type=Path, required=True)
    args = parser.parse_args()
    job, output = args.job, args.output
    runtime = args.runtime.resolve()
    assignment = read(args.assignment)
    sessions = assignment['assignments']['a100']['sessions']
    expected_turns = assignment['assignments']['a100']['turns']
    assert expected_turns > 0 and len(sessions) == len(set(sessions))
    assert assignment['alpha'] == 2
    assert assignment['identity'] == hashlib.sha256(json.dumps(
        {k: v for k, v in assignment.items() if k != 'identity'}, sort_keys=True,
        separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()
    run_id = 'quality-focus-alpha2-a100-20261031-v1'
    setup = job / 'setup'
    setup.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix='umm-a100-focus-'))
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONPATH=str(runtime / 'src'),
        TMPDIR=str(temp), XDG_CACHE_HOME=str(temp / 'cache'), TRITON_CACHE_DIR=str(temp / 'triton'),
        TORCHINDUCTOR_CACHE_DIR=str(temp / 'inductor'), CUDA_CACHE_PATH=str(temp / 'cuda'),
        VLLM_CACHE_ROOT=str(temp / 'vllm'), TORCH_EXTENSIONS_DIR=str(temp / 'extensions'),
        FLASHINFER_WORKSPACE_BASE=str(temp / 'flashinfer'), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
        VLLM_NO_USAGE_STATS='1', DO_NOT_TRACK='1', OMP_NUM_THREADS='4', VLLM_USE_FLASHINFER_SAMPLER='0',
        NO_PROXY='127.0.0.1,localhost', no_proxy='127.0.0.1,localhost',
        LANCE_FOCUS_SELECTION_POLICY='compatible', FOCUS_A100_JOB=str(job),
        LD_LIBRARY_PATH=str(ROOT / 'tools/cuda-compat/compat') + ':' + str(ROOT / 'envs/quality-judge/lib')
            + ':' + os.environ.get('LD_LIBRARY_PATH', ''))
    uuids = subprocess.check_output(['nvidia-smi', '--query-gpu=uuid', '--format=csv,noheader'], text=True).splitlines()
    if socket.gethostname() != 'JZS-0805--001' or len(uuids) != 8: raise RuntimeError('Unexpected A100 host')
    write(job / 'launch.json', dict(runtime=str(runtime), output=str(output), gpu_uuids=uuids,
        selector_gpus=uuids[:4], lance_gpu=uuids[4], alpha=2, selection_policy='compatible',
        smoke_turns=2, full_turns=expected_turns, assignment=str(args.assignment), assignment_identity=assignment['identity'], started=time.time(), pid=os.getpid(), temp_directory=str(temp)))
    vlm = worker = None
    finished = threading.Event()
    thread = threading.Thread(target=telemetry, args=(job, output, finished), daemon=True)
    thread.start()
    def interrupted(*_): raise KeyboardInterrupt()
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    try:
        original_receipt = ROOT / 'models/Qwen3.8-Flash-Next-FP8/download-receipt.json'
        receipt = read(original_receipt)
        if receipt.get('status') == 'verified':
            manifest = read(ROOT / 'download_jobs/Qwen3.8-Flash-Next-FP8.manifest.json')
            files = {}
            for row in manifest['files']:
                lfs = row.get('lfs') or {}
                files[row['rfilename']] = dict(bytes=row['size'], lfs_sha256=lfs.get('sha256') or lfs.get('oid'))
            receipt = dict(receipt, status='downloaded', files=files,
                destination=str(ROOT / 'models/Qwen3.8-Flash-Next-FP8'), original_download_status='verified')
        write(setup / 'model-download.json', receipt)
        shutil.copyfile(ROOT / 'outputs/quality_judge_pilot_20261029_v1/sm80-patch.json', setup / 'sm80-patch.json')
        while True:
            used = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid', '--format=csv,noheader'], text=True).splitlines()
            if not set(used).intersection(uuids[:5]): break
            write(job / 'state.json', dict(state='waiting_for_allocated_gpus', time=time.time()))
            time.sleep(15)
        command = [str(VLM_PYTHON), '-B', '-u', '-m', 'vllm.entrypoints.cli.main', 'serve',
            str(ROOT / 'models/Qwen3.8-Flash-Next-FP8'), '--served-model-name', MODEL,
            '--host', '127.0.0.1', '--port', str(args.port), '--tensor-parallel-size', '4',
            '--pipeline-parallel-size', '1', '--distributed-executor-backend', 'mp',
            '--enable-expert-parallel', '--all2all-backend', 'naive', '--dtype', 'bfloat16',
            '--moe-backend', 'marlin', '--engram-config', '{"cpu_offload":true}',
            '--kv-cache-memory-bytes', '2147483648', '--gpu-memory-utilization', '0.90',
            '--kv-cache-dtype', 'bfloat16', '--attention-config.indexer_kv_dtype', 'bf16',
            '--max-model-len', '32768', '--max-num-seqs', '1', '--max-num-batched-tokens', '4096',
            '--limit-mm-per-prompt', '{"image":10,"video":0}', '--mm-processor-kwargs', '{"max_pixels":1048576}',
            '--reasoning-parser', 'qwen3', '--no-enable-prefix-caching', '--enforce-eager']
        write(job / 'selector-launch.json', dict(command=command, gpu_uuids=uuids[:4], time=time.time()))
        def start_selector():
            with (job / 'selector.log').open('a') as log:
                return subprocess.Popen(command, env=dict(env, CUDA_VISIBLE_DEVICES=','.join(uuids[:4])),
                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        def recover_selector(previous):
            code = previous.poll()
            stop(previous)
            with (job / 'selector-restarts.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(time=time.time(), previous_exit=code)) + '\n')
            time.sleep(15)
            return start_selector()
        vlm = start_selector()
        write(job / 'state.json', dict(state='loading_selector', pid=vlm.pid, time=time.time()))
        base_url = f'http://127.0.0.1:{args.port}/v1'
        while True:
            if vlm.poll() is not None: vlm = recover_selector(vlm)
            try:
                with urllib.request.urlopen(base_url + '/models', timeout=3) as response: models = json.load(response)
                if any(row['id'] == MODEL for row in models['data']): break
            except (OSError, ValueError): pass
            time.sleep(5)
        lance_env = dict(env, CUDA_VISIBLE_DEVICES=uuids[4])
        script = str(runtime / 'scripts/quality_focus_a100.py')
        write(job / 'state.json', dict(state='waiting_for_lance_download', selector_ready=True, time=time.time()))
        while not (ROOT / 'models/Lance/download-receipt.json').exists():
            if vlm.poll() is not None: vlm = recover_selector(vlm)
            time.sleep(10)
        receipt = read(ROOT / 'models/Lance/download-receipt.json')
        if receipt.get('status') != 'verified' or receipt.get('revision') != '7395315758865e6f56ab87ad06a88c7ac172f056':
            raise RuntimeError('Lance fixed-version download incomplete')
        if not (output / 'plan.json').exists():
            prepare = [str(BASE_PYTHON), '-B', '-u', script, 'prepare', '--output', str(output),
                '--run-id', run_id, '--alpha', '2', '--selection', 'all',
                '--dataset', str(ROOT / 'dataset/优质评测样本'), '--model', str(ROOT / 'models/Lance'),
                '--model-receipt', str(setup / 'model-download.json'), '--base-url', base_url, '--gpu-uuid', uuids[4]]
            with (job / 'prepare.log').open('a') as log: subprocess.run(prepare, env=lance_env, stdout=log, stderr=subprocess.STDOUT, check=True)
        plan = read(output / 'plan.json')
        if plan['sessions'] != sessions:
            if (output / 'results').exists():
                raise RuntimeError('Cannot change assignment after inference starts')
            assert set(sessions) <= set(plan['sessions'])
            plan['sessions'] = sessions
            plan['turns'] = expected_turns
            plan['execution']['worker_id'] = 'quality-focus'
            plan['execution_assignment'] = assignment
            plan['fingerprint'] = hashlib.sha256(json.dumps(
                {k: v for k, v in plan.items() if k != 'fingerprint'}, sort_keys=True,
                separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()
            write(output / 'plan.json', plan)
        assert plan['alpha'] == 2 and plan['turns'] == expected_turns
        assert plan['execution_assignment']['identity'] == assignment['identity']
        run = [str(BASE_PYTHON), '-B', '-u', script, 'run', '--output', str(output),
            '--run-id', run_id, '--resume']
        while True:
            write(job / 'state.json', dict(state='loading_lance' if not (output / 'smoke.json').exists() else 'resuming_full', time=time.time()))
            with (job / 'worker.log').open('a') as log:
                worker = subprocess.Popen(run, env=lance_env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                while worker.poll() is None:
                    if vlm.poll() is not None: vlm = recover_selector(vlm)
                    time.sleep(5)
                code = worker.returncode
            stop(worker); worker = None
            if code == 0: break
            if vlm.poll() is not None: vlm = recover_selector(vlm)
            write(job / 'state.json', dict(state='worker_restarting', previous_exit=code, time=time.time(), **counts(output)))
            time.sleep(30)
        coverage = counts(output)
        pending = read(output / 'pending-sessions.json').get('sessions', [])
        complete = coverage['pairs'] == expected_turns and not pending
        write(job / 'state.json', dict(state='complete' if complete else 'finished_with_pending',
            **coverage, expected_turns=expected_turns, pending_sessions=pending, time=time.time()))
        write(output / 'completion.json', dict(complete=complete, **coverage, expected_turns=expected_turns,
            pending_sessions=pending, scoring_started=False, first_outputs_preserved=True, time=time.time()))
    except BaseException as error:
        write(job / 'state.json', dict(state='needs_attention', error=repr(error), time=time.time(), **counts(output)))
        raise
    finally:
        stop(worker); stop(vlm)
        finished.set(); thread.join(timeout=15)
        shutil.rmtree(temp)
        write(job / 'cleanup.json', dict(owned_process_groups_stopped=True, temporary_directory_removed=str(temp), time=time.time()))


if __name__ == '__main__': main()
