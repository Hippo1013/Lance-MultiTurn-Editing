"""Independent read-only recomputation of published paired means and evidence binding."""
from __future__ import annotations
from collections import Counter
import math
from pathlib import Path
from .common import *


def validate(args):
    m=manifest(args.output);summary=read(args.output/'summary/summary.json')
    assert summary['manifest_sha256']==sha(args.output/'manifest.json')
    for baseline in m['baselines']:
        for evidence in baseline['evidence'].values():check(evidence['path'],evidence['sha256'])
    per={c:dict(mae=[],delta=[],transitions=Counter(),cc={k:[] for k in CC_KEYS}) for c in CONDITIONS}
    files={};calls=0
    for r in m['records']:
        check_record(r);values={}
        for stage in ('pixels','if','cc'):
            p=result_path(args.output,stage,r);v=read(p)
            assert v['input_identity']==r['input_identity']
            assert v['status'] in (('not_applicable','passed') if stage=='cc' else ('passed',))
            files[str(p.relative_to(args.output))]=sha(p);values[stage]=v
        p=per[r['condition']];mae=values['pixels']['mae'];new=values['if']['score'];old=r['baseline_if']
        assert 0<=mae<=255 and new in (0,1) and old in (0,1)
        p['mae'].append(mae);p['delta'].append((new-old)*100);p['transitions'][f'{old}{new}']+=1
        assert values['if']['source']==r['previous'] and values['if']['target']==r['target']
        assert values['cc']['original']==r['original'] and values['cc']['target']==r['target']
        for k in CC_KEYS:
            a=r['baseline_cc'][k];b=values['cc']['values'][k]
            if a is not None and b is not None:p['cc'][k].append(b-a)
        for call in values['if']['calls']:
            assert call['status']=='passed' and call['response'].strip()
            bp=Path(call['batch']['path']);check(bp,call['batch']['sha256']);batch=read(bp);i=call['batch']['index']
            req=batch['requests'][i]
            assert req['request_identity']==call['request_identity']
            assert req['key']==call['key'] and req['call_index']==call['call_index']
            assert batch['sampling'][i]==call['sampling']
            assert batch['outputs'][i]['prompt_token_ids']==call['prompt_token_ids']
            assert batch['outputs'][i]['output_token_ids']==call['output_token_ids']
            assert batch['outputs'][i]['response']==call['response']
            for message in call['messages']:
                if isinstance(message['content'],list):
                    for x in message['content']:
                        if x['type']=='image_url':check(x['evidence_path'],x['jpeg_sha256'])
            calls+=1
    for c,p in per.items():
        s=summary['conditions'][c]
        assert len(p['mae'])==572 and sum(p['transitions'].values())==572
        assert dict(p['transitions'])=={k:v for k,v in s['transitions'].items() if v}
        assert abs(math.fsum(p['mae'])/572-s['mae']['mean'])<1e-10
        assert abs(math.fsum(p['delta'])/572-s['delta_if_pp']['mean'])<1e-10
        for k,ds in p['cc'].items():
            assert len(ds)==s['cc'][k]['paired']
            if ds:assert abs(math.fsum(ds)/len(ds)-s['cc'][k]['delta']['mean'])<1e-10
    if len(CONDITIONS)>7:
        # Independently rebuild the simultaneous cutoff from raw stage results.
        import numpy as np
        from .statistics import cluster_weights
        bases=sorted(m['baselines'],key=lambda b:int(b['sid']))
        lookup={(r['sid'],r['condition']):r for r in m['records']}
        d=np.array([[(read(result_path(args.output,'if',lookup[(b['sid'],c)]))['score']-b['if_score'])*100 for c in CONDITIONS] for b in bases])
        w=cluster_weights([b['group'] for b in bases])
        means=d.mean(0);replicates=w@d/w.sum(1)[:,None]
        maxima=np.max(np.abs(replicates-means),axis=1)
        cutoff=float(np.quantile(maxima,.95))
        assert abs(cutoff-summary['simultaneous_if']['cutoff_pp'])<1e-10
        for i,c in enumerate(CONDITIONS):
            assert np.allclose(summary['simultaneous_if']['intervals'][c],[means[i]-cutoff,means[i]+cutoff],atol=1e-10,rtol=0)
        for card in range(4):
            config=read(args.output/'production'/f'card_{card}.json')
            assert config['status']=='passed' and config['concurrency']==1
            assert config['manifest_sha256']==sha(args.output/'manifest.json')
            check(config['selection']['path'],config['selection']['sha256'])
    # Deterministic sample reopens images and uses an independent scalar byte loop.
    from PIL import Image
    sample=[r for r in m['records'] if int(r['sid'])%37==0]
    for r in sample:
        with Image.open(r['native']['path']) as a,Image.open(r['target']['path']) as b:
            aa=a.convert('RGB').tobytes();bb=b.convert('RGB').tobytes()
            value=sum(abs(x-y) for x,y in zip(aa,bb))/len(aa)
        assert abs(value-read(result_path(args.output,'pixels',r))['mae'])<1e-12
    for src in m['source'].values():
        if isinstance(src,dict) and 'sha256' in src:check(src['path'],src['sha256'])
    # A valid numeric table is insufficient when a requested deliverable is absent.
    import csv
    required=[args.output/'summary'/n for n in ('summary.json','paired_rows.json','paired_rows.csv')]
    required+=[args.output/'report/分析结果.md']
    stems=('steps_matrix','layers_matrix') if len(CONDITIONS)>7 else ('pixel_distribution','if_transitions','pixel_if_joint','cc_differences','mae_by_transition')
    for stem in stems:
        required.extend(args.output/'report'/f'{stem}.{ext}' for ext in ('png','pdf'))
    case_names=[]
    for i,c in enumerate(summary['cases']):
        sid,turn,condition=c['key'].split(':')
        case_names.append(f'{i:03d}_{sid}_{condition}.png')
    actual_cases={p.name for p in (args.output/'report/cases').glob('*.png')}
    assert actual_cases==set(case_names)
    required.extend(args.output/'report/cases'/n for n in case_names)
    records_by_key={r['key']:r for r in m['records']}
    for case,name in zip(summary['cases'],case_names):
        record=records_by_key[case['key']]
        with Image.open(args.output/'report/cases'/name) as canvas:
            assert canvas.size==(2560,600)
            for column,field in enumerate(('original','previous','native','target')):
                crop=canvas.crop((column*512,88,(column+1)*512,600)).convert('RGB')
                digest=hashlib.sha256(b'RGB:512:512:'+crop.tobytes()).hexdigest()
                assert digest==record[field]['pixel_sha256'],(name,field)
    for p in required:
        assert p.is_file() and p.stat().st_size>0,str(p)
        if p.suffix=='.png':
            with Image.open(p) as image:image.load()
    with (args.output/'summary/paired_rows.csv').open(newline='') as stream:csv_rows=list(csv.DictReader(stream))
    assert len(csv_rows)==len(CONDITIONS)*572 and len({(r['sid'],r['condition']) for r in csv_rows})==len(CONDITIONS)*572
    lookup={(r['sid'],r['condition']):r for r in m['records']}
    assert {(r['sid'],r['condition']) for r in csv_rows}==set(lookup)
    for row in csv_rows:
        record=lookup[(row['sid'],row['condition'])]
        assert int(row['if_score'])==read(result_path(args.output,'if',record))['score']
        assert abs(float(row['mae'])-read(result_path(args.output,'pixels',record))['mae'])<1e-12
    artifact_hashes={str(p.relative_to(args.output)):sha(p) for p in required}
    write(args.output/'validation.json',dict(status='passed',at=now(),records=len(CONDITIONS)*572,sessions=572,
        coverage={c:572 for c in CONDITIONS},judge_calls=calls,independent_pixel_samples=len(sample),
        manifest_sha256=sha(args.output/'manifest.json'),summary_sha256=sha(args.output/'summary/summary.json'),
        stage_sha256=files,artifact_sha256=artifact_hashes,checks=['source preservation','paired identities','first-response batch mapping',
        'independent means and transition counts','CC paired denominators','independent RGB byte-loop sample','case canvas pixel binding']))
