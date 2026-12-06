#!/usr/bin/env python3
"""CPU deployment of the original MICE detector and reward-server endpoints."""
import argparse
import functools
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import tempfile
import threading
import time

os.environ['CUDA_VISIBLE_DEVICES'] = ''
from quality_native_pilot import RUN, SOURCES, module, read, write


def main():
    p = argparse.ArgumentParser()
    p.add_argument('kind', choices=['detector', 'reward'])
    a = p.parse_args()
    sys.modules['kernels'] = None
    import transformers.utils.import_utils as imports
    imports._kernels_available = False
    import torch
    torch.set_num_threads(8)
    from quality_native_metrics import wait_assets
    lock = wait_assets(['dinov3-l16', 'bert-base-uncased', 'groundingdino-swint'])
    os.environ.update(VLLM_MODEL_PATH='qwen38', VLLM_URL='http://127.0.0.1:38382/v1', GROUNDINGDINO_URL='http://127.0.0.1:38384', VLM_TEMPERATURE='0.6', DINOV3_PATH=lock['models']['dinov3-l16']['path'], HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    if a.kind == 'reward':
        service = module('native_mice_reward_service', SOURCES / 'mice/rewards/reward_server/edival_reward_server.py')
        assert service.DINOV3_BUNDLE is not None
        assert next(service.DINOV3_BUNDLE[0].parameters()).device.type == 'cpu'
        service.app.run(host='127.0.0.1', port=38383, debug=False, threaded=True, use_reloader=False)
        return
    sys.path.insert(0, str(SOURCES / 'groundingdino'))
    import groundingdino.util.inference as inference
    from flask import request
    original_predict = inference.predict
    inference.predict = functools.partial(original_predict, device='cpu')
    original_load_model = inference.load_model
    inference.load_model = functools.partial(original_load_model, device='cpu')
    service = module('native_grounding_service', SOURCES / 'mice/rewards/reward_server/groundingdino_server.py')
    def terminate(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, terminate)
    with tempfile.TemporaryDirectory(prefix='umm-native-grounding-') as temp:
        src = SOURCES / 'groundingdino/groundingdino/config/GroundingDINO_SwinT_OGC.py'
        # The same native config with only the local path of the original BERT model.
        text = src.read_text().replace('"bert-base-uncased"', repr(lock['models']['bert-base-uncased']['path']))
        config = Path(temp) / src.name
        config.write_text(text)
        os.environ.update(GROUNDING_CONFIG_PATH=str(config), GROUNDING_WEIGHT_PATH=lock['models']['groundingdino-swint']['path'])
        native_torch_load = torch.load
        def original_checkpoint_load(*args, **kwargs):
            kwargs.setdefault('weights_only', False)
            return native_torch_load(*args, **kwargs)
        torch.load = original_checkpoint_load
        try:
            service.load_model_once()
        finally:
            torch.load = native_torch_load
        assert next(service.grounding_model.parameters()).device.type == 'cpu'
        write(RUN / 'grounding-deployment.json', {'device': 'cpu', 'native_config_sha256': hashlib.sha256(src.read_bytes()).hexdigest(), 'local_config_sha256': hashlib.sha256(config.read_bytes()).hexdigest(), 'config_change': 'BERT checkpoint path only', 'checkpoint': lock['models']['groundingdino-swint'], 'cpu_predict_adapter': 'original predict(device=cpu)', 'created_unix': time.time()})
        counter = 0
        mutex = threading.Lock()
        @service.app.after_request
        def capture(response):
            nonlocal counter
            if request.path == '/detect':
                with mutex:
                    counter += 1
                    folder = RUN / 'grounding-requests' / f'{counter:04d}'
                    folder.mkdir(parents=True)
                (folder / 'request.json').write_bytes(request.get_data())
                (folder / 'response.json').write_bytes(response.get_data())
            return response
        service.app.run(host='127.0.0.1', port=38384, debug=False, threaded=True, use_reloader=False)


if __name__ == '__main__':
    main()
