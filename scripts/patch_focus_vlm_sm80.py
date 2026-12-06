#!/usr/bin/env python3
"""Isolate vLLM in the selector venv and make pinned FP8 lookup a byte copy.

The upstream lookup only gathers rows. Byte views avoid Triton's unsupported
fp8e4nv type on SM80 without converting or requantizing checkpoint values.
The Lance environment is read-only throughout.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base-prefix',type=Path,required=True)
    p.add_argument('--selector-prefix',type=Path,required=True)
    p.add_argument('--receipt',type=Path,required=True)
    args=p.parse_args()
    base=args.base_prefix.resolve()/'lib/python3.12/site-packages'
    target=args.selector_prefix.resolve()/'lib/python3.12/site-packages'
    if base==target or args.receipt.exists():raise ValueError('Fresh isolated selector installation required')
    relative=Path('models/qwen4_exp/nvidia/ngram_embedding.py')
    original=(base/'vllm'/relative).read_text()
    before='''        if flat_ids.numel():
            _lookup_ple_embedding_from_pinned_kernel[(flat_ids.numel(),)](
                self._uva_weight,
                flat_ids,
                output,
'''
    after='''        if flat_ids.numel():
            # Row lookup is a bitwise gather. Keep FP8 bytes untyped on SM80.
            lookup_weight, lookup_output = self._uva_weight, output
            if self.weight.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
                lookup_weight = lookup_weight.view(torch.uint8)
                lookup_output = lookup_output.view(torch.uint8)
            _lookup_ple_embedding_from_pinned_kernel[(flat_ids.numel(),)](
                lookup_weight,
                flat_ids,
                lookup_output,
'''
    if original.count(before)!=1:raise ValueError('Upstream lookup changed; review patch before applying')
    if (target/'vllm').exists():raise FileExistsError('Selector already has its own vLLM; inspect it before replacing')
    shutil.copytree(base/'vllm',target/'vllm',symlinks=True,
                    ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    metadata=list(base.glob('vllm-*.dist-info'))
    if len(metadata)!=1:raise ValueError('Ambiguous vLLM distribution metadata')
    shutil.copytree(metadata[0],target/metadata[0].name)
    patched=original.replace(before,after)
    path=target/'vllm'/relative
    path.write_text(patched)
    digest=lambda text:hashlib.sha256(text.encode()).hexdigest()
    if digest((base/'vllm'/relative).read_text())!=digest(original):raise ValueError('Base environment changed')
    receipt=dict(status='patched',patch='sm80-ple-fp8-byte-gather-v1',base=str(base),selector=str(target),
                 module=str(relative),base_sha256=digest(original),patched_sha256=digest(patched),
                 weight_conversion=False)
    args.receipt.parent.mkdir(parents=True,exist_ok=True)
    args.receipt.write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt))


if __name__=='__main__':main()
