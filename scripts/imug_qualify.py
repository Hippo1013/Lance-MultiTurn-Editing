#!/usr/bin/env python3
"""Bounded engineering workflow over genuine requests; never starts formal work."""
import argparse,concurrent.futures,json,time,traceback,math
from pathlib import Path
from lance_mice.imug_data import read,write,sha

def qualify(a,gpu):
    root=a.root;group='A' if gpu==0 else 'B';work=root/'workers'/f'gpu{gpu}'
    fid=read(root/'runtime_identity.json')['fingerprint'];base=root.parents[1]
    preflight=read(base/'preflight/r1/preflight.json')['samples']
    original=base/f'engineering/r3/batches/initial_{group}_B16'
    first=read(original/'batch.receipt.json')['records'];shape=first[0]['size']
    samples={r['session_id']:r for r in preflight}
    rows=sorted([r for r in preflight if r['target_size']==shape],key=lambda r:(-r['turns'],r['session_id']))
    current=[]
    def status(phase,**extra):write(work/'qualification.json',dict(phase=phase,group=group,time=time.time(),**extra),replace=True)
    def await_batch(dest):
        while True:
            if (dest/'validation.json').exists():
                v=read(dest/'validation.json')
                if v['status']!='passed' or sha(dest/'batch.receipt.json')!=v['receipt_sha256']:raise ValueError('Invalid completed batch')
                return v
            if (dest/'worker_failure.json').exists() or read(work/'status.json')['state']=='failed':raise RuntimeError('Worker failure: '+str(dest))
            if (root/'QUALIFY_STOP').exists():raise RuntimeError('Qualification explicitly stopped')
            time.sleep(3)
    def execute(name,requests,*,cold=False):
        dest=root/'batches'/name
        job=dict(run_fingerprint=fid,output_directory=str(dest),requests=requests,clear_cache=cold)
        inbox=work/'inbox'/(name+'.json')
        if inbox.exists():
            if read(inbox)!=job:raise ValueError('Qualification job changed')
        else:write(inbox,job)
        status(name,batch_size=len(requests));v=await_batch(dest)
        current.append(dict(batch=name,**{k:v[k] for k in ['batch_size','images_per_hour','end_to_end_seconds','peak_reserved_gib','memory_margin_gib']}))
        write(work/'measurements.json',current,replace=True)
        return dest,v
    def initial(n):return [dict(session_id=s['session_id'],group=group,turn=1,history_images=[]) for s in rows[:n]]
    def second_round_search(chain_requests,chain_dir,chain_cold):
        # Earliest accepted first output per ID, never selected by appearance.
        sources=[original,(a.initial_root or root)/f'batches/initial_{group}_B24']
        sources+=sorted((root/'batches').glob(f'tune_{group}_B*'),key=lambda p:int(p.name.rsplit('B',1)[1]))
        first_map={}
        for directory in sources:
            if not (directory/'validation.json').exists():continue
            receipt=read(directory/'batch.receipt.json')
            for r in receipt['records']:
                h=r['request'];sid=h['session_id']
                if h['group']!=group or len(h['instructions'])!=1:raise ValueError('First-history source')
                path=directory/f"{r['index']}.png"
                if sha(path)!=r['file_sha256']:raise ValueError('First-history image changed')
                first_map.setdefault(sid,str(path))
        eligible=[s for s in rows if s['session_id'] in first_map]
        frozen=root/'history_sources'/f'{group}_first.json'
        if frozen.exists():
            if read(frozen)!=first_map:raise ValueError('Canonical engineering history changed')
        else:write(frozen,first_map)
        if chain_cold:baseline=read(chain_dir/'validation.json')
        else:
            # This also verifies deterministic reconstruction after cache eviction.
            _,baseline=execute(f'second_{group}_B16_cold',chain_requests,cold=True)
        measured={16:baseline};best=16;n=24
        cap_file=root/f'second_round_cap_{group}.json'
        reviewed_cap=read(cap_file)['batch_size'] if cap_file.exists() else len(eligible)
        while n<=len(eligible):
            requests=[dict(session_id=s['session_id'],group=group,turn=2,history_images=[first_map[s['session_id']]]) for s in eligible[:n]]
            _,v=execute(f'second_{group}_B{n}',requests,cold=True);measured[n]=v
            if v['memory_margin_gib']<5:break
            candidate=max(measured,key=lambda b:measured[b]['images_per_hour'] if measured[b]['memory_margin_gib']>=5 else 0)
            if candidate==best:break
            best=candidate
            lower=max(k for k in measured if k<n)
            slope=max(.1,(v['peak_reserved_gib']-measured[lower]['peak_reserved_gib'])/(n-lower))
            cap=math.floor(n+(v['memory_margin_gib']-5)/slope);cap-=cap%2
            # Reserved memory can remain flat after a larger previous batch;
            # live tensor growth must still bound the next candidate.
            allocated_slope=max(.1,(v['peak_allocated_gib']-measured[lower]['peak_allocated_gib'])/(n-lower))
            live_margin=v['peak_reserved_gib']+v['memory_margin_gib']-5-v['peak_allocated_gib']
            cap=min(cap,math.floor(n+live_margin/allocated_slope));cap-=cap%2
            next_n=min(32 if n==24 else ((n*3//2+7)//8)*8,cap,len(eligible),reviewed_cap)
            if next_n<=n:break
            n=next_n
        write(work/'second_round_selection.json',dict(best_batch=best,candidates=measured,scope='real second-turn history; cold cache'),replace=True)
    old=read(original/'validation.json');v=await_batch((a.initial_root or root)/f'batches/initial_{group}_B24')
    measured={16:old,24:v};best=max(measured,key=lambda n:measured[n]['images_per_hour'])
    n=32 if best==24 else 20
    while n<=len(rows):
        dest,v=execute(f'tune_{group}_B{n}',initial(n),cold=True);measured[n]=v
        # Reserve 4 GiB physically, plus 1 GiB for CUDA/framework allocations
        # outside the PyTorch allocator. NVML independently checks the result.
        if v['memory_margin_gib']<5:break
        candidate=max(measured,key=lambda b:measured[b]['images_per_hour'] if measured[b]['memory_margin_gib']>=5 else 0)
        if candidate==best:break
        best=candidate
        if n==20:break
        proposed=48 if n==32 else ((n*3//2+7)//8)*8
        lower=max(k for k in measured if k<n)
        slope=max(.1,(v['peak_reserved_gib']-measured[lower]['peak_reserved_gib'])/(n-lower))
        capacity=math.floor(n+(v['memory_margin_gib']-5)/slope)
        capacity-=capacity%2
        if capacity<=n:break
        next_n=min(proposed,capacity,len(rows))
        if next_n<=n:break
        n=next_n
    write(work/'short_history_selection.json',dict(best_batch=best,candidates=measured,scope='first-turn cold cache; long history separately qualified'),replace=True)
    # The first B16 outputs remain the canonical engineering history.
    history={r['request']['session_id']:[str(original/f"{r['index']}.png")] for r in first}
    chain_batches=[]
    for turn in range(2,6):
        active=[sid for sid in history if samples[sid]['turns']>=turn]
        requests=[dict(session_id=sid,group=group,turn=turn,history_images=history[sid][:]) for sid in active]
        name=f'chain_{group}_t{turn}_B{len(requests)}';existing=work/'inbox'/(name+'.json')
        cold=(turn==2) if not existing.exists() else bool(read(existing).get('clear_cache',False))
        dest,v=execute(name,requests,cold=cold)
        chain_batches.append(str(dest))
        for r in read(dest/'batch.receipt.json')['records']:
            history[r['request']['session_id']].append(str(dest/f"{r['index']}.png"))
        if turn==2:second_round_search(requests,dest,cold)
    # Fixed first and fifth-turn histories, two deterministic positions each.
    reference_batches=[]
    long_ids=[sid for sid in history if samples[sid]['turns']==5]
    for turn,ids in [(1,[first[0]['request']['session_id'],first[-1]['request']['session_id']]),(5,[long_ids[0],long_ids[-1]])]:
        for k,sid in enumerate(ids):
            request=dict(session_id=sid,group=group,turn=turn,history_images=history[sid][:turn-1])
            dest,_=execute(f'paired_{group}_t{turn}_{k}_B1',[request],cold=True);reference_batches.append(str(dest))
    # Mixed history lengths exercise real masks, separate RoPE, and tail mapping.
    ids=long_ids[:3]
    requests=[dict(session_id=sid,group=group,turn=t,history_images=history[sid][:t-1]) for sid,t in zip(ids,[1,2,5])]
    mixed,_=execute(f'mixed_{group}_t125_B3',requests,cold=True)
    write(work/'qualification_main_receipt.json',dict(status='passed',first_batch=str(original),chain_batches=chain_batches,
        references=reference_batches,mixed=str(mixed),short_history_selection=read(work/'short_history_selection.json')),replace=True)
    status('main_complete')

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--initial-root',type=Path);a=p.parse_args()
    def guarded(gpu):
        try:qualify(a,gpu)
        except BaseException:
            write(a.root/'workers'/f'gpu{gpu}'/'qualification_failure.json',dict(traceback=traceback.format_exc()),replace=True)
            print(traceback.format_exc(),flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(guarded,[0,1]))

if __name__=='__main__':main()
