"""GroundingDINO detection service for MICE (official groundingdino_server.py on one GPU).

The official server is unchanged except for deployment: local BERT path in the
config, and multi-scale deformable attention through GroundingDINO's own
PyTorch reference implementation, because the optional compiled CUDA op is
not built in this environment. exp0 ran the same reference path on CPU.
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

from .common import read_json, sha256_file, utc, write_json


def detector(run, port):
    config = read_json(Path(run) / "config.json")
    sources = Path(config["sources_root"])
    models = config["models"]
    sys.modules["kernels"] = None
    import transformers.utils.import_utils as imports

    imports._kernels_available = False
    import torch

    sys.path.insert(0, str(sources / "groundingdino"))
    import groundingdino.models.GroundingDINO.ms_deform_attn as deform

    def reference_apply(value, spatial_shapes, level_start_index, sampling_locations, attention_weights, im2col_step):
        return deform.multi_scale_deformable_attn_pytorch(value, spatial_shapes, sampling_locations, attention_weights)

    deform.MultiScaleDeformableAttnFunction.apply = staticmethod(reference_apply)
    from .common import load_module

    service = load_module("native_grounding_service", sources / "mice/rewards/reward_server/groundingdino_server.py")
    from flask import request

    folder = Path(run) / "services" / "detector"
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="exp1-grounding-") as temp:
        source = sources / "groundingdino/groundingdino/config/GroundingDINO_SwinT_OGC.py"
        text = source.read_text().replace('"bert-base-uncased"', repr(models["bert-base-uncased"]))
        local = Path(temp) / source.name
        local.write_text(text)
        os.environ.update(GROUNDING_CONFIG_PATH=str(local), GROUNDING_WEIGHT_PATH=models["groundingdino-swint"],
                          HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        native_load = torch.load

        def checkpoint_load(*args, **kwargs):
            kwargs.setdefault("weights_only", False)
            return native_load(*args, **kwargs)

        torch.load = checkpoint_load
        try:
            service.load_model_once()
        finally:
            torch.load = native_load
        device = next(service.grounding_model.parameters()).device
        write_json(folder / "deployment.json", {
            "time": utc(), "pid": os.getpid(), "port": port, "device": str(device),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "native_config_sha256": sha256_file(source), "local_config_sha256": sha256_file(local),
            "config_change": "BERT checkpoint path only", "deformable_attention": "multi_scale_deformable_attn_pytorch",
            "checkpoint": models["groundingdino-swint"]})

        @service.app.after_request
        def count(response):
            if request.path == "/detect":
                with (folder / "requests.log").open("a") as handle:
                    handle.write(f"{utc()} {response.status_code} {len(request.get_data())}\n")
            return response

        service.app.run(host="127.0.0.1", port=port, debug=False, threaded=True, use_reloader=False)


def main():
    sys.modules["kernels"] = None
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=["detector"])
    parser.add_argument("--run", required=True)
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    detector(args.run, args.port)


if __name__ == "__main__":
    main()
