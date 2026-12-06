from __future__ import annotations
from collections import Counter
from pathlib import Path
import statistics
import time
from .common import *
from .batching import restore_messages, semantic_messages
from .scoring import Judge
from .telemetry import DeviceSampler
from .compatibility import difference_kind, acceptance_policy, permitted


def benchmark_rows(m):
    rows=[]
    for b in m['benchmark']['baselines']:
        r=dict(b,condition='native',key=f"{b['sid']}:3:native",target=b['native'])
        r['input_identity']=identity(r);rows.append(r)
    return rows


def compare_flow(results,m,policy=None):
    policy=policy or {'mode':'strict'}
    refs={f"{r['sid']}:3:native":r for r in m['benchmark']['baselines']}
    differences=[]
    for result in results:
        ref=refs[result['key']];actual=result['calls'];expected=ref['calls'];why=[]
        if result['score']!=ref['if_score']:why.append('IF')
        if result['reason']!=ref['if_reason']:why.append('reason')
        if len(actual)!=len(expected):why.append('branch_call_count')
        for i,(a,e) in enumerate(zip(actual,expected)):
            if semantic_messages(a['messages'])!=semantic_messages(e['messages']):why.append(f'input:{i}')
            if any(a['sampling'][k]!=v for k,v in e['sampling'].items()):why.append(f'sampling:{i}')
            if a['output_token_ids']!=e['output_token_ids'] and not permitted(e,a,policy):why.append(f'tokens:{i}')
            if a['prompt_token_ids']!=e['prompt_token_ids']:why.append(f'prompt_tokens:{i}')
            if a['response']!=e['response'] and not permitted(e,a,policy):why.append(f'response:{i}')
        if why:differences.append(dict(key=result['key'],differences=why))
    return differences


def choose_config(curves):
    valid=[r for r in curves if r['status']=='passed']
    if not valid:raise RuntimeError('No compatible concurrency, including B1')
    best=max(r['images_per_hour'] for r in valid)
    return min((r for r in valid if r['images_per_hour']>=best*.98),key=lambda r:r['concurrency'])


def run_packets(judge,m,b,folder):
    import torch
    from vllm import SamplingParams
    path=folder/'result.json'
    if path.exists():return read(path)
    packets=m['benchmark']['packets'];messages=[restore_messages(x['messages']) for x in packets]
    params=[SamplingParams(**x['sampling']) for x in packets]
    torch.cuda.reset_peak_memory_stats();monitor=DeviceSampler(judge.gpu).start();start=time.monotonic();outputs=[];sizes=[]
    try:
        for offset in range(0,len(packets),b):
            ms=messages[offset:offset+b];sp=params[offset:offset+b]
            if len(ms)==1:raw=judge.llm.chat(messages=ms[0],sampling_params=sp[0],use_tqdm=False)
            else:raw=judge.llm.chat(messages=ms,sampling_params=sp,use_tqdm=False)
            if len(raw)!=len(ms):raise RuntimeError('Packet response count differs')
            outputs.extend(serialize_output(x) for x in raw);sizes.append(len(ms))
        seconds=time.monotonic()-start
        differences=[dict(packet_id=p['packet_id'],kind=difference_kind(p,o),tokens=o['output_token_ids']!=p['output_token_ids'],
            prompt_tokens=o['prompt_token_ids']!=p['prompt_token_ids'],response=o['response']!=p['response'])
            for o,p in zip(outputs,packets) if o['output_token_ids']!=p['output_token_ids']
            or o['response']!=p['response'] or o['prompt_token_ids']!=p['prompt_token_ids']]
        violations=[d for d in differences if not (getattr(judge,'policy',{}).get('mode')=='binary_format_only' and d['kind']=='binary_format_only')]
        value=dict(status='passed' if not violations else 'incompatible',concurrency=b,
            seconds=seconds,requests=len(packets),requests_per_second=len(packets)/seconds,
            peak_torch_allocated_bytes=torch.cuda.max_memory_allocated(),batch_sizes=sizes,
            differences=differences,violations=violations,acceptance_policy=getattr(judge,'policy',{}),outputs=outputs,at=now())
    except BaseException as exc:
        value=dict(status='failed',concurrency=b,error=f'{type(exc).__name__}: {exc}',
                   partial_count=len(outputs),outputs=outputs,at=now())
    value['device_telemetry']=monitor.stop()
    value['parent_torch_allocated_bytes']=value.pop('peak_torch_allocated_bytes',None)
    write(path,value);return value


def run_flow(judge,m,b,folder):
    import torch
    path=folder/'summary.json'
    if path.exists():return read(path)
    torch.cuda.reset_peak_memory_stats();monitor=DeviceSampler(judge.gpu).start()
    try:
        value=judge.run(benchmark_rows(m),folder,b)
        differences=compare_flow(value['results'],m,getattr(judge,'policy',None))
        write(folder/'results.json',value['results'])
        value.pop('results')
        value.update(status='passed' if not differences else 'incompatible',differences=differences,
            concurrency=b,peak_torch_allocated_bytes=torch.cuda.max_memory_allocated(),at=now())
    except BaseException as exc:value=dict(status='failed',concurrency=b,error=f'{type(exc).__name__}: {exc}',at=now())
    value['device_telemetry']=monitor.stop()
    value['parent_torch_allocated_bytes']=value.pop('peak_torch_allocated_bytes',None)
    write(path,value);return value


def benchmark(args):
    m=manifest(args.output);card=args.shard
    folder=args.output/'benchmark'
    if args.attempt:
        if not args.attempt.replace('_','').isalnum():raise ValueError('Invalid engineering attempt name')
        folder=folder/args.attempt
    folder=folder/f'card_{card}';folder.mkdir(parents=True,exist_ok=True)
    write(folder/'manifest.json',dict(official_source=m['official_source'],model_root=m['model_root']))
    judge=Judge(m,folder,args.gpu,1)
    judge.policy=acceptance_policy(args.output)
    def progress(**kw):
        write(folder/'progress.json',dict(at=now(),**kw),replace=True)
    try:
        # Real untimed warm-up is explicit engineering evidence, never a formal score.
        from vllm import SamplingParams
        warm=folder/'warmup.json'
        if not warm.exists():
            p=m['benchmark']['packets'][0]
            response=judge.llm.chat(messages=restore_messages(p['messages']),sampling_params=SamplingParams(**p['sampling']),use_tqdm=False)
            write(warm,dict(status='completed',purpose='untimed engineering warmup',outputs=[serialize_output(x) for x in response]))
        packets=[];flows=[];repeats=[]
        if args.requests_only:
            for b in m['benchmark']['order']:
                progress(state='running',phase='engineering_packets_only',concurrency=b)
                packets.append(run_packets(judge,m,b,folder/'packets'/f'b{b:02d}'))
            completed=[r for r in packets if 'requests_per_second' in r]
            best=max(completed,key=lambda r:r['requests_per_second'])
            write(folder/'request_curve_summary.json',dict(status='engineering_only',
                formal_IF_authorized=False,manifest_sha256=sha(args.output/'manifest.json'),
                raw_fastest_concurrency=best['concurrency'],raw_fastest_requests_per_second=best['requests_per_second'],
                curves=[{k:v for k,v in r.items() if k!='outputs'} for r in packets],at=now()))
            progress(state='completed',phase='engineering_packets_only',concurrency=best['concurrency'])
            return
        if args.flows_only:
            for b in m['benchmark']['order']:
                progress(state='running',phase='engineering_flows_only',concurrency=b)
                flows.append(run_flow(judge,m,b,folder/'flow'/f'b{b:02d}'))
            completed=[r for r in flows if 'images_per_hour' in r]
            finalists=sorted(set([1]+[r['concurrency'] for r in sorted(completed,key=lambda r:-r['images_per_hour'])[:3]]))
            for b in finalists:
                trials=[]
                for repeat in range(3):
                    progress(state='running',phase='engineering_flow_repeats',concurrency=b,repeat=repeat)
                    trials.append(run_flow(judge,m,b,folder/'repeats'/f'b{b:02d}'/f'r{repeat}'))
                valid=[r for r in trials if 'images_per_hour' in r]
                repeats.append(dict(concurrency=b,trials=trials,
                    images_per_hour=statistics.median(r['images_per_hour'] for r in valid) if len(valid)==3 else None))
            best=max((r for r in repeats if r['images_per_hour'] is not None),key=lambda r:r['images_per_hour'])
            write(folder/'flow_curve_summary.json',dict(status='engineering_only',production_configuration_selected=False,
                manifest_sha256=sha(args.output/'manifest.json'),raw_fastest_concurrency=best['concurrency'],
                raw_fastest_images_per_hour=best['images_per_hour'],curves=flows,repeats=repeats,at=now()))
            progress(state='completed',phase='engineering_flows_only',concurrency=best['concurrency'])
            return
        if args.card_check:
            search=read(args.output/'benchmark/card_0/selection.json')
            order=[1]+[b for b in search['compatible_ranking'] if b!=1]
        else:order=m['benchmark']['order']
        for b in order:
            progress(state='running',phase='packets',concurrency=b)
            packet=run_packets(judge,m,b,folder/'packets'/f'b{b:02d}')
            packets.append(packet)
            if b==1 and packet['status']!='passed':
                write(folder/'blocked.json',dict(status='blocked',reason='B1 differs from frozen first responses',
                    packet_summary=bound(folder/'packets/b01/result.json')))
                raise RuntimeError('B1 packet replay differs from history; formal IF blocked')
            # Measure complete IF even for token-incompatible batch sizes, for the engineering curve.
            if packet['status']!='failed':
                progress(state='running',phase='flow',concurrency=b)
                flow=run_flow(judge,m,b,folder/'flow'/f'b{b:02d}')
                if packet['status']!='passed' and flow['status']=='passed':flow={**flow,'status':'incompatible_packets'}
                flows.append(flow)
                if b==1 and flow['status']!='passed':
                    write(folder/'blocked.json',dict(status='blocked',reason='B1 full IF differs from frozen evidence'))
                    raise RuntimeError('B1 IF replay differs from history; formal IF blocked')
                if args.card_check and b!=1 and flow['status']=='passed':break
        valid=sorted((r for r in flows if r['status']=='passed'),key=lambda r:-r['images_per_hour'])
        finalists=sorted(set([1]+[r['concurrency'] for r in valid[:3]]))
        for b in finalists:
            trials=[]
            for repeat in range(3):
                progress(state='running',phase='repeats',concurrency=b,repeat=repeat)
                result=run_flow(judge,m,b,folder/'repeats'/f'b{b:02d}'/f'r{repeat}')
                trials.append(result)
            good=all(r['status']=='passed' for r in trials)
            repeats.append(dict(status='passed' if good else 'incompatible',concurrency=b,
                images_per_hour=statistics.median(r['images_per_hour'] for r in trials) if good else None,
                trials=trials))
        selected=choose_config(repeats)
        ranking=[r['concurrency'] for r in sorted((r for r in repeats if r['status']=='passed'),key=lambda r:-r['images_per_hour'])]
        packet_valid=[r for r in packets if r['status']=='passed']
        value=dict(status='passed',selected_concurrency=selected['concurrency'],
            selected_images_per_hour=selected['images_per_hour'],compatible_ranking=ranking,
            request_fastest=max(packet_valid,key=lambda r:r['requests_per_second'])['concurrency'],
            manifest_sha256=sha(args.output/'manifest.json'),acceptance_policy=judge.policy,load_seconds=judge.load_seconds,
            tested_concurrencies=order,packet_curve=[{k:v for k,v in r.items() if k!='outputs'} for r in packets],
            flow_curve=flows,repeats=repeats,at=now())
        write(folder/'selection.json',value)
        if args.attempt and card==0:
            canonical=args.output/'benchmark/card_0/selection.json'
            write(canonical,dict(**value,source_selection=bound(folder/'selection.json')))
        write(args.output/'production'/f'card_{card}.json',dict(status='passed',concurrency=selected['concurrency'],
            manifest_sha256=sha(args.output/'manifest.json'),acceptance_policy=judge.policy,selection=bound(folder/'selection.json'),at=now()))
        progress(state='completed',concurrency=selected['concurrency'])
    finally:judge.close()
