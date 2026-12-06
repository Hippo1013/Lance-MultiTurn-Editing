#!/usr/bin/env python3
"""Verify the native sampler selection and unchanged temperature-zero argmax."""
import argparse
import hashlib
import json
import os
import pathlib

import torch
from vllm.v1.sample.ops.topk_topp_sampler import TopKTopPSampler, flashinfer_sampler_supported
from vllm.v1.sample.sampler import Sampler


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=pathlib.Path, required=True)
    args = parser.parse_args()
    assert os.environ['VLLM_USE_FLASHINFER_SAMPLER'] == '0'
    assert flashinfer_sampler_supported() is False
    native = TopKTopPSampler(logprobs_mode='raw_logprobs')
    assert native.forward.__name__ == 'forward_native'
    torch.manual_seed(42)
    for dtype in [torch.float32, torch.bfloat16, torch.float16]:
        logits = torch.randn(8, 257, device='cuda', dtype=dtype)
        assert torch.equal(Sampler.greedy_sample(logits).cpu(), logits.cpu().argmax(dim=-1))
        logits[:, :2] = 100
        assert bool((Sampler.greedy_sample(logits) == 0).all())
    source = pathlib.Path(__import__('inspect').getfile(Sampler))
    result = {'status': 'passed', 'flashinfer_sampler_supported': False,
              'native_forward': native.forward.__name__, 'greedy_argmax_equal': True,
              'tie_first_index_equal': True, 'capability': torch.cuda.get_device_capability(),
              'sampler_source_sha256': hashlib.sha256(source.read_bytes()).hexdigest()}
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result), flush=True)
