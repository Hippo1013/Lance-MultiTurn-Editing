"""Qualify archived engineering trials without obtaining another judge answer."""
from .common import *
from .compatibility import acceptance_policy,difference_kind
from .benchmark import choose_config

def qualify(root=DEFAULT_OUTPUT):
    m=manifest(root);policy=acceptance_policy(root)
    if policy['mode']=='strict':raise RuntimeError('Explicit format approval required for archived B1')
    packets=root/'benchmark/request_curve/card_0';flows=root/'benchmark/full_flow_curve/card_0'
    curve=read(packets/'request_curve_summary.json');full=read(flows/'flow_curve_summary.json')
    assert curve['manifest_sha256']==full['manifest_sha256']==sha(root/'manifest.json')
    checks=[]
    for b in range(1,33):
        path=packets/'packets'/f'b{b:02d}'/'result.json';r=read(path)
        assert len(r['outputs'])==len(m['benchmark']['packets'])
        kinds=[difference_kind(p,o) for p,o in zip(m['benchmark']['packets'],r['outputs'])]
        checks.append(dict(concurrency=b,status='passed' if all(k in ('exact','binary_format_only') for k in kinds) else 'incompatible',
            counts={k:kinds.count(k) for k in set(kinds)},source=bound(path)))
    eligible={c['concurrency'] for c in checks if c['status']=='passed'}
    trials=[]
    for r in full['repeats']:
        b=r['concurrency']
        if b not in eligible:continue
        initial=read(flows/'flow'/f'b{b:02d}'/'summary.json')
        ts=[read(flows/'repeats'/f'b{b:02d}'/f'r{i}'/'summary.json') for i in range(3)]
        if initial['status']=='passed' and all(t['status']=='passed' and not t['differences'] for t in ts):
            trials.append(dict(status='passed',concurrency=b,images_per_hour=r['images_per_hour'],
                initial=bound(flows/'flow'/f'b{b:02d}'/'summary.json'),
                trials=[bound(flows/'repeats'/f'b{b:02d}'/f'r{i}'/'summary.json') for i in range(3)]))
    selected=choose_config(trials)
    value=dict(status='passed',manifest_sha256=sha(root/'manifest.json'),acceptance_policy=policy,
        selected_concurrency=selected['concurrency'],selected_images_per_hour=selected['images_per_hour'],
        compatible_ranking=[r['concurrency'] for r in sorted(trials,key=lambda r:-r['images_per_hour'])],
        packet_checks=checks,flow_checks=trials,source_curves=[bound(packets/'request_curve_summary.json'),bound(flows/'flow_curve_summary.json')],
        qualification='archived trials; no new model calls',runtime=runtime_identity(),at=now())
    path=root/'benchmark/card_0/selection.json';write(path,value)
    write(root/'production/card_0.json',dict(status='passed',concurrency=selected['concurrency'],manifest_sha256=sha(root/'manifest.json'),
        acceptance_policy=policy,selection=bound(path),at=now()))
    print('qualified',selected['concurrency'],selected['images_per_hour'])
if __name__=='__main__':qualify()
