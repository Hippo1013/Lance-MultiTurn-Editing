#!/usr/bin/env python3
"""Export only the explicitly requested small pilot to an offline viewer bundle."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tarfile


def read(path):return json.loads(path.read_text())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.mkdir()
    root=a.project;data=read(Path('/media/datasets/lihaoran/chs/dataset/优质评测样本/dataset.json'))
    items={s['session_id']:s for s in data['samples']}
    cache_names={'lme':'LME-Bench-viewer','weave':'WEAVEBench-viewer','i2ebench':'I2EBench-MultiRound-viewer'}
    caches={k:read(Path('/media/datasets/lihaoran/chs/dataset')/v/'translations.zh-CN.json') for k,v in cache_names.items()}
    assets={}
    def asset(path):
        key=sha(path);name='images/'+key+'.png';target=a.output/name
        if not target.exists():target.parent.mkdir(exist_ok=True);shutil.copyfile(path,target)
        assets[name]=dict(sha256=key,bytes=path.stat().st_size)
        return name
    groups=[]
    for label,name in [('alpha5','quality_focus_pilot_a5_20261029_v2'),('alpha10','quality_focus_pilot_a10_20261029_v2')]:
        output=root/'outputs'/name;plan=read(output/'plan.json');sessions=[]
        for sid in plan['sessions']:
            directory=output/'results'/sid
            paths=sorted(directory.glob('turn_*.json'),key=lambda x:int(x.stem.split('_')[-1]))
            if not paths:continue
            item=items[sid];instructions=[]
            for text in item['instructions']:
                key=hashlib.sha256(text.encode()).hexdigest();translation=caches[item['dataset']]['entries'][key]
                assert translation['en']==text and translation['zh']
                instructions.append(dict(en=text,zh=translation['zh'],translation_id=key))
            images=[asset(directory/'turn_0_input.png')];turns=[]
            for path in paths:
                meta=read(path);n=meta['turn'];assert n==len(images)
                backend=meta['backend'];focus=read(directory/'focus'/str(n)/'focus.json');assert focus==backend['focus_selection']
                image=asset(directory/f'turn_{n}.png');images.append(image)
                e=backend['intervention']
                turns.append(dict(turn=n,focus=focus['focus'],focus_sha256=focus['focus_sha256'],
                    input_hashes=meta['input_hashes'],output_hash=meta['output_hash'],seed=backend['seed'],
                    counts=e['object_token_counts'],attention=e['summary'],wall_seconds=meta['wall_seconds'],
                    selector_identity=focus['selector_identity'],mapping=[dict(id=x['id'],count=len(x['keys']),boxes=x.get('boxes')) for x in e['focus_mapping']]))
            sessions.append(dict(id=sid,instructions=instructions,images=images,turns=turns))
        groups.append(dict(id=label,alpha=plan['alpha'],label='α = '+str(int(plan['alpha'])),
            partial=(label=='alpha10'),plan_fingerprint=plan['fingerprint'],sessions=sessions))
    catalog=dict(schema='focus-pilot-offline-v1',groups=groups,assets=assets,
        translation_models={k:v['model'] for k,v in caches.items()},
        scope='alpha5 complete 17 turns; alpha10 canceled pilot 1 completed turn; no full-run data, GT, or attention arrays')
    assert sum(len(s['turns']) for s in groups[0]['sessions'])==17
    assert sum(len(s['turns']) for s in groups[1]['sessions'])==1
    (a.output/'catalog.json').write_text(json.dumps(catalog,ensure_ascii=False,indent=2))
    with tarfile.open(a.output.with_suffix('.tar'),'w') as archive:
        for path in sorted(a.output.rglob('*')):
            if path.is_file():archive.add(path,arcname=str(path.relative_to(a.output)))
    print(json.dumps(dict(turns=18,images=len(assets),archive=str(a.output.with_suffix('.tar')))))


if __name__=='__main__':main()
