#!/usr/bin/env python3
"""Bitwise GPU proof for the isolated pinned-row lookup compatibility fix."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import torch
import vllm
from vllm.models.qwen4_exp.nvidia.ngram_embedding import Qwen4ExpPLEPinnedHostEmbedding
from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--selector-prefix',type=Path,required=True)
    args=p.parse_args()
    if not Path(vllm.__file__).resolve().is_relative_to(args.selector_prefix.resolve()):
        raise ValueError('Test imported shared Lance vLLM instead of the isolated copy')
    torch.manual_seed(7)
    rows=[]
    ids=torch.tensor([[0,5,8,21,22,4],[5,15,5,50,6,12]],device='cuda')
    for dtype in (torch.float8_e4m3fn,torch.float8_e5m2,torch.bfloat16):
        if dtype==torch.bfloat16:
            weight=torch.randn(17,320).to(dtype).pin_memory()
        else:
            # Include every byte code, NaN encodings and signs: gather must
            # preserve their bits rather than perform floating-point math.
            weight=torch.arange(17*320,dtype=torch.int64).remainder(256).to(torch.uint8).reshape(17,320).pin_memory().view(dtype)
        fake=SimpleNamespace(weight=weight,_uva_weight=get_accelerator_view_from_cpu_tensor(weight),
            embedding_dim=320,_block_d=512,shard_indices=SimpleNamespace(org_vocab_start_index=5,org_vocab_end_index=22))
        output=Qwen4ExpPLEPinnedHostEmbedding._lookup(fake,ids)
        expected=torch.zeros((*ids.shape,320),dtype=dtype)
        for index in range(ids.numel()):
            value=int(ids.flatten()[index])
            if 5<=value<22:expected.flatten(0,1)[index].copy_(weight[value-5])
        if not torch.equal(output.cpu().view(torch.uint8),expected.view(torch.uint8)):
            raise ValueError(f'Lookup changed row bytes for {dtype}')
        reused=torch.empty_like(output)
        Qwen4ExpPLEPinnedHostEmbedding._lookup(fake,ids,output=reused)
        if not torch.equal(reused.view(torch.uint8),output.view(torch.uint8)):raise ValueError('Prefetch-buffer result differs')
        empty=Qwen4ExpPLEPinnedHostEmbedding._lookup(fake,ids[:0])
        if tuple(empty.shape)!=(0,6,320):raise ValueError('Empty lookup shape changed')
        rows.append(dict(dtype=str(dtype),bitwise_equal=True,nonowned_zero=True,prefetch_equal=True))
    # The unmodified dequantization is ordinary Torch conversion and scaling.
    finite=torch.linspace(-3,3,17*320).reshape(17,320).to(torch.float8_e4m3fn).pin_memory()
    fake.weight=finite;fake._uva_weight=get_accelerator_view_from_cpu_tensor(finite)
    copied=Qwen4ExpPLEPinnedHostEmbedding._lookup(fake,ids)
    expected=torch.zeros((*ids.shape,320),dtype=torch.bfloat16)
    for i,value in enumerate(ids.cpu().flatten().tolist()):
        if 5<=value<22:expected.flatten(0,1)[i].copy_(finite[value-5].to(torch.bfloat16)*.125)
    actual=copied.to(torch.bfloat16)*.125
    if not torch.equal(actual.cpu(),expected):raise ValueError('FP8 dequantization result changed')
    result=dict(status='passed',device=torch.cuda.get_device_name(),capability=torch.cuda.get_device_capability(),
                vllm=str(Path(vllm.__file__).resolve()),rows=rows,dequantization_equal=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':main()
