"""Request partitioning and persisted packed-execution evidence validation."""
from __future__ import annotations


def split_wave(tasks):
    """No dummy samples: greedily use validated sizes, including a single tail."""
    result=[];offset=0
    while offset<len(tasks):
        size=next(n for n in (12,8,4,2,1) if n<=len(tasks)-offset)
        result.append(tasks[offset:offset+size]);offset+=size
    return result


def validate_execution(meta,entry):
    ev=meta['batch_execution'];n=ev['batch_size'];i=ev['index']
    assert n in (1,2,4,8,12) and type(i) is int and 0<=i<n
    requests=ev['requests'];assert len(requests)==n
    assert len({r['key'] for r in requests})==n
    current=requests[i]
    assert current['session_id']==entry['session_id']==meta['session_id']
    assert current['input_hashes']==entry['input_hashes']==meta['image_hashes']
    assert current['seed']==entry['seed']==meta['seed']
    assert ev['one_model_per_gpu'] is True
    if n==1:return
    assert ev['native_mask_poison_exact'] is True and ev['native_cross_request_exact'] is True
    shapes=ev['model_forward_shapes'];assert len(shapes)==30
    assert [x['step'] for x in shapes]==list(range(1,31))
    assert {x['q'][0] for x in shapes}=={n,2*n}
    assert all(x['q'][1:]==[1026,16,128] for x in shapes)
    assert all(x['k'][0]==x['q'][0] and x['k'][2:]==[2,128] for x in shapes)
    cfg_steps=sum(x['q'][0]==2*n for x in shapes)
    audit=meta['cache_identity_audit'];assert len(audit['batch_padding'])==36
    for layer in range(36):
        assert audit['checks'][f'negative_key:layer{layer}']==cfg_steps
        padding=audit['batch_padding'][str(layer)]
        assert len(padding)==1 and type(padding[0]) is int and padding[0]>=0
    for row in meta['intervention']['rows']:
        assert row['physical_key_padding']==audit['batch_padding'][str(row['layer']-1)][0]
    assert ev['cfg_normalization']=='native _combine_cfg_per_request; independent 1024-token norms'
