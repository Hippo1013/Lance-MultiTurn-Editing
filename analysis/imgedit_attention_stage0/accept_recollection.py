"""Independent saved-image, exact coverage and source binding acceptance."""
import argparse,json,socket
from pathlib import Path
from PIL import Image
import numpy as np
from common import *
from pipeline import layout_audit

def pixels(path):
    with Image.open(path) as im:
        rgb=im.convert('RGB');h=hashlib.sha256(f'RGB:{rgb.width}:{rgb.height}:'.encode());h.update(rgb.tobytes());return h.hexdigest()

def main(host,pilot):
    assert socket.gethostname()==HOSTS[host]
    root=PROJECT/'outputs/attention_recollection'/TASK;original=PROJECT/'outputs/sixrun_20261007/imgedit_chat/run';runtime=PROJECT/'runtime'/(TASK+'_r2')
    manifest=json.loads((runtime/'recollection_manifest.json').read_text())
    for name,digest in manifest['files'].items():assert sha(runtime/name)==digest,name
    sessions={json.loads(p.read_text())['session_id']:json.loads(p.read_text()) for p in sorted(original.glob('*/*/session.json'))}
    stages=['pilot_20261013'] if pilot else ['full_gpu0','full_gpu1'];seen=set();records=[];checks=[];max_error=0
    for stage in stages:
        p=root/stage;c=json.loads((p/'completion.json').read_text());dispatch=json.loads((root/'dispatch'/(stage+'.json')).read_text())
        assert c['status']==dispatch['status']=='passed' and c['all_outputs_exact'] and c['all_real_identity_checks_passed']
        assert c['runtime_manifest_sha256']==sha(runtime/'recollection_manifest.json') and c['worker_script_sha256']==sha(Path(__file__).with_name('recollect.py'))
        assert dispatch['temporary_directory_removed'] and dispatch['burn_restart_sent']
        selected=json.loads((p/'selection.json').read_text())['sessions']
        if not pilot:assert selected==sorted(sessions)[int(stage[-1])::2]
        expected={(sid,t,mode) for sid in selected for t in range(1,len(sessions[sid]['instructions'])+1) for mode in (['observed','unobserved'] if pilot else ['observed'])}
        actual={(r['session_id'],r['turn'],r['mode']) for r in c['records']};assert len(actual)==len(c['records']) and actual==expected
        for rec in c['records']:
            sid,t,mode=rec['session_id'],rec['turn'],rec['mode'];assert (sid,t,mode) not in seen;seen.add((sid,t,mode))
            jp=p/'run'/sid/mode/f'turn_{t}.json';j=json.loads(jp.read_text());src=original/sid/f'turn_{t}.json';old=json.loads(src.read_text());b=j['backend']
            assert sha(src)==j['original_turn_json_sha256'] and j['session_fingerprint']==sessions[sid]['fingerprint']
            history=[original/sid/'turn_0_input.png']+[original/sid/f'turn_{k}.png' for k in range(1,t)]
            assert [pixels(q) for q in history]==j['input_hashes']==old['input_hashes']==b['image_hashes']
            assert pixels(jp.with_suffix('.png'))==pixels(original/sid/f'turn_{t}.png')==old['output_hash']==j['output_hash']==rec['output_hash']
            assert b['size']==[768,768] and b['seed']==old['backend']['seed']
            audit=b['cache_identity_audit'];layers=list(range(36)) if pilot else [0,35]
            assert audit['status']=='passed' and audit['layers']==layers
            assert all(audit['checks'][f'target_query:layer{k}']==30 for k in layers)
            if mode=='observed':
                ap=jp.with_name(f'turn_{t}.attention.npz');assert sha(ap)==rec['attention_sha256']==b['attention']['sha256']
                with np.load(ap,allow_pickle=False) as z:
                    layout_audit(z,j)
                    assert np.all(z['region_token_counts'][:,0]==9) and np.all(z['region_token_counts'][:,1]==36)
                max_error=max(max_error,b['attention']['max_reference_absolute_error'])
            records.append(dict(session_id=sid,turn=t,mode=mode,receipt_sha256=sha(jp),output_rgb_sha256=rec['output_hash']))
        checks.append({'stage':stage,'completion_sha256':sha(p/'completion.json'),'dispatch_sha256':sha(root/'dispatch'/(stage+'.json'))})
    if not pilot:assert {(s,t) for s,t,m in seen}=={(s,t) for s,v in sessions.items() for t in range(1,len(v['instructions'])+1)}
    out=root/('gates/pilot_local.json' if pilot else 'validation/recollection_independent_completion.json')
    if out.exists():raise FileExistsError(out)
    evidence=dict(status='passed',format='target-token-region-stats-v2',scope='pilot' if pilot else 'host_shard_only',host=host,sessions=len({s for s,t,m in seen}),turns=len(seen),actual_observed_turns=sum(m=='observed' for s,t,m in seen),runtime_manifest_sha256=sha(runtime/'recollection_manifest.json'),worker_script_sha256=sha(Path(__file__).with_name('recollect.py')),max_reference_absolute_error=max_error,checks=checks,records=records,validator_sha256=sha(Path(__file__)))
    atomic_json(out,evidence);print(json.dumps({k:evidence[k] for k in ['status','scope','sessions','turns','actual_observed_turns','max_reference_absolute_error']}))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--host',required=True,choices=HOSTS);p.add_argument('--pilot',action='store_true');a=p.parse_args();main(a.host,a.pilot)
