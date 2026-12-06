#!/usr/bin/env python3
"""Own the alpha=2 A100 TP8 Qwen backend while preserving native scoring requests."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
from contextlib import contextmanager
import shutil
import threading
import time
import sys
import urllib.request

ROOT = Path('/home/chs')
RUN = Path(sys.argv[1])
PY = ROOT / 'envs/quality-judge-sm80/bin/python'
UUIDS = ['GPU-d42f2d7c-1e5e-9a0d-e705-3af32d899b56', 'GPU-c249b8be-7a35-8190-051e-573ddd34cd5c', 'GPU-54d946c6-d80b-c9d7-e60b-9a36da461ea7', 'GPU-2c452076-d0a8-ac22-8aab-e0e28fb588cf', 'GPU-4444d31b-b902-fbb4-47f7-808a94d84f45', 'GPU-ce441ccb-3ea2-7695-b2cd-4a6320e7a214', 'GPU-d13fd5b1-65fe-9994-b070-01b4ca7311df', 'GPU-5d6c4f3a-cf1b-0804-7350-0f6a06bab392']


def write(name, value):
    p = RUN / name
    t = p.with_suffix('.tmp')
    t.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    t.replace(p)


@contextmanager
def temporary_directory():
    path = subprocess.check_output(['mktemp', '-d', '/tmp/umm-alpha2-native-judge.XXXXXX'], text=True).strip()
    try:
        yield path
    finally:
        shutil.rmtree(path)


def main():
    RUN.mkdir(exist_ok=True)
    assert subprocess.check_output(['hostname'], text=True).strip() == 'JZS-0805--001'
    assert subprocess.check_output(['nvidia-smi', '--query-gpu=uuid', '--format=csv,noheader'], text=True).split() == UUIDS
    while subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], text=True).strip():
        write('model-stage.json', {'state': 'waiting_for_free_gpus', 'updated_unix': time.time()})
        time.sleep(10)
    old = ROOT / 'Lance-MultiTurn-Editing/runtime/quality_judge_pilot_20261029_r9/scripts/run_quality_judge_pilot.py'
    spec = importlib.util.spec_from_file_location('verified_backend', old)
    backend = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(backend)
    backend.compatibility()  # Checks the existing SM80 patch; never invokes the old scorer.
    receipt = ROOT / 'models/Qwen3.8-Flash-Next-FP8/download-receipt.json'
    assert hashlib.sha256(receipt.read_bytes()).hexdigest() == '1167f11c955e129c3c1dfb168b85784f4226223addbca69b6d9bde7d2a3f681e'
    model = ROOT / 'models/Qwen3.8-Flash-Next-FP8'
    args = [str(PY), '-m', 'vllm.entrypoints.cli.main', 'serve', str(model), '--served-model-name', 'qwen38', '--host', '127.0.0.1', '--port', '38581', '--tensor-parallel-size', '8', '--distributed-executor-backend', 'mp', '--dtype', 'bfloat16', '--max-model-len', '32768', '--max-num-seqs', '24', '--max-num-batched-tokens', '8192', '--gpu-memory-utilization', '0.90', '--limit-mm-per-prompt', '{"image":12,"video":0}', '--mm-processor-kwargs', '{"max_pixels":1048576}', '--enforce-eager', '--reasoning-parser', 'qwen3', '--default-chat-template-kwargs', '{"enable_thinking":false}', '--enable-expert-parallel', '--all2all-backend', 'naive', '--moe-backend', 'marlin', '--engram-config', '{"cpu_offload":true}', '--kv-cache-dtype', 'bfloat16', '--attention-config.indexer_kv_dtype', 'bf16']
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=','.join(UUIDS), PYTHONDONTWRITEBYTECODE='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', VLLM_NO_USAGE_STATS='1', DO_NOT_TRACK='1', OMP_NUM_THREADS='4', NCCL_CUMEM_ENABLE='0', VLLM_USE_FLASHINFER_SAMPLER='0')
    env['LD_LIBRARY_PATH'] = '/home/chs/tools/cuda-compat/compat:/home/chs/envs/quality-judge/lib:' + env.get('LD_LIBRARY_PATH', '')
    server = None
    stopped = threading.Event()
    def telemetry():
        with (RUN / 'gpu-telemetry.jsonl').open('x') as out:
            while not stopped.is_set():
                p = subprocess.run(['nvidia-smi', '--query-gpu=index,uuid,utilization.gpu,memory.used,memory.total,power.draw', '--format=csv,noheader,nounits'], text=True, capture_output=True)
                out.write(json.dumps({'unix': time.time(), 'csv': p.stdout.strip(), 'exit_code': p.returncode}) + '\n')
                out.flush()
                stopped.wait(5)
    threading.Thread(target=telemetry, daemon=True).start()
    def stop_signal(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop_signal)
    with temporary_directory() as temp:
        for k in ['TMPDIR', 'XDG_CACHE_HOME', 'TRITON_CACHE_DIR', 'TORCHINDUCTOR_CACHE_DIR', 'VLLM_CACHE_ROOT', 'FLASHINFER_WORKSPACE_BASE', 'TORCH_EXTENSIONS_DIR']:
            env[k] = temp + '/' + k
            Path(env[k]).mkdir()
        write('model-launch.json', {'args': args, 'gpu_uuids': UUIDS, 'created_unix': time.time(), 'model_revision': '236dfdf285828023ca3bcd3f37366c58a3469b13', 'backend_mode': 'nonthinking model backend; native request sampling knobs are preserved', 'controller_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
        try:
            write('model-stage.json', {'state': 'loading', 'updated_unix': time.time()})
            with (RUN / 'model-server.log').open('x') as log:
                server = subprocess.Popen(args, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            (RUN / 'model-server.pid').write_text(str(server.pid))
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            start = time.time()
            while True:
                if server.poll() is not None:
                    raise RuntimeError('Model server exited; inspect model-server.log')
                try:
                    with opener.open('http://127.0.0.1:38581/health', timeout=2) as response:
                        if response.status == 200:
                            break
                except Exception:
                    pass
                if time.time() - start > 3600:
                    raise TimeoutError('Startup exceeded one hour')
                time.sleep(3)
            write('model-stage.json', {'state': 'ready', 'updated_unix': time.time()})
            while not (RUN / 'release-model.json').exists():
                if server.poll() is not None:
                    raise RuntimeError('Model server exited during evaluation')
                time.sleep(3)
        finally:
            if server is not None:
                try:
                    os.killpg(server.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    server.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    os.killpg(server.pid, signal.SIGKILL)
                    server.wait()
            stopped.set()
            write('model-stage.json', {'state': 'released', 'updated_unix': time.time()})


if __name__ == '__main__':
    main()
