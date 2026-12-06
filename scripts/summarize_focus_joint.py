#!/usr/bin/env python3
"""Read validated joint-pilot outputs and summarize timing, mapping and resources."""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import statistics


def read(path):return json.loads(path.read_text())


def require(value,message):
    if not value:raise ValueError(message)


def group(root,alpha):
    plan=read(root/'plan.json')
    receipt=read(root/'validation.json')
    require(receipt['status']=='passed' and receipt['complete'] and receipt['fingerprint']==plan['fingerprint'],'Complete validation required')
    require(plan['alpha']==alpha,'Wrong strength')
    rows=[]
    for sid in plan['sessions']:
        for path in sorted((root/'results'/sid).glob('turn_*.json'),key=lambda p:int(p.stem.split('_')[-1])):
            meta=read(path);b=meta['backend'];e=b['intervention']
            require(e['status']=='passed' and e['unselected_output_exact'] and e['selected_positions']==1080,'Missing intervention checks')
            rows.append(dict(session=sid,turn=meta['turn'],wall_seconds=meta['wall_seconds'],
                vlm_seconds=b['focus_client_wall_seconds'],selector_original_seconds=b['focus_selection']['seconds'],
                selector_reused=b['focus_response_reused'],lance_seconds=b['lance_wall_seconds'],stages=b['seconds'],
                vlm_prompt_tokens=(b['focus_selection'].get('usage') or {}).get('prompt_tokens'),
                vlm_completion_tokens=(b['focus_selection'].get('usage') or {}).get('completion_tokens'),
                peak_lance_allocated_gib=b['peak_memory_bytes']/2**30,key_counts=e['object_token_counts'],
                summary=e['summary'],selected_images=[x['image_id'] for x in b['focus_selection']['focus']['images']],
                selected_texts=[x['instruction_id'] for x in b['focus_selection']['focus']['texts']],
                input_hashes=meta['input_hashes'],output_hash=meta['output_hash'],focus_sha256=b['focus_selection']['focus_sha256'],
                selected_keys=e['key_positions'],seed=b['seed'],started=b['focus_round_started_unix'],completed=b['focus_round_completed_unix']))
    require(len(rows)==plan['turns']==receipt['turns'],'Output coverage changed')
    workers=[read(p) for p in root.glob('worker-*.json')]
    require(workers and read(root/'status.json')['state']=='exited','Worker did not exit normally')
    require(not list(root.rglob('error.json')),'Saved request errors present')
    def stats(values):return dict(total=sum(values),mean=statistics.mean(values),median=statistics.median(values),minimum=min(values),maximum=max(values))
    metrics={key:stats([r[key] for r in rows]) for key in ('wall_seconds','vlm_seconds','lance_seconds')}
    metrics['stages']={key:stats([r['stages'][key] for r in rows]) for key in sorted({k for r in rows for k in r['stages']})}
    metrics.update(peak_lance_allocated_gib=max(r['peak_lance_allocated_gib'] for r in rows),
        max_formula_error=max(r['summary']['max_formula_error'] for r in rows),
        max_normalization_error=max(r['summary']['max_normalization_error'] for r in rows),
        model_load_seconds=[w['model_load_seconds'] for w in workers],
        worker_seconds=sum(w['seconds'] for w in workers),cached_selections=sum(r['selector_reused'] for r in rows))
    metrics['max_vlm_prompt_tokens']=max((r['vlm_prompt_tokens'] for r in rows if r['vlm_prompt_tokens'] is not None),default=None)
    return dict(alpha=alpha,fingerprint=plan['fingerprint'],selector_identity=plan['selector_identity'],
        turns=len(rows),metrics=metrics,rows=rows,interval=[min(w['started_unix'] for w in workers),max(w['completed_unix'] for w in workers)])


def resources(root,groups):
    result={}
    for path in sorted(root.glob('hosts/*/resources.jsonl')):
        windows={'service':None,**{name:content['interval'] for name,content in groups.items()}}
        summaries={}
        samples=[json.loads(line) for line in path.read_text().splitlines()]
        for name,interval in windows.items():
            selected=[s for s in samples if interval is None or interval[0]<=s['time']<=interval[1]]
            require(selected,f'No resource samples for {path.parent.name}/{name}')
            peaks=defaultdict(float);processes=defaultdict(float);errors=Counter()
            for sample in selected:
                for uuid,used,total,util in sample['gpus']:peaks[uuid]=max(peaks[uuid],float(used)/1024)
                for uuid,pid,used in sample['processes']:processes[uuid+'/'+pid.strip()]=max(processes[uuid+'/'+pid.strip()],float(used)/1024)
                errors.update(k for k in sample if k.endswith('_error'))
            summaries[name]=dict(samples=len(selected),gpu_peak_gib=dict(peaks),process_gpu_peak_gib=dict(processes),
                cgroup_memory_peak_gib=max(int(s['memory.current']) for s in selected)/2**30,query_errors=dict(errors))
            summaries[name]['median_sample_interval_seconds']=statistics.median(
                b['time']-a['time'] for a,b in zip(selected,selected[1:])) if len(selected)>1 else None
        result[path.parent.name]=summaries
    require(len(result)==2,'Both instance resource traces required')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--alpha5',type=Path,required=True)
    p.add_argument('--alpha10',type=Path,help='Optional second strength; omitted when its pilot is canceled')
    p.add_argument('--resources',type=Path,required=True)
    p.add_argument('--resume',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    require(not args.output.exists(),'Use a fresh report file')
    groups={'alpha5':group(args.alpha5,5)}
    if args.alpha10:
        groups['alpha10']=group(args.alpha10,10)
        require(groups['alpha5']['selector_identity']==groups['alpha10']['selector_identity'],'Selector changed between strengths')
    first5={r['session']:r for r in groups['alpha5']['rows'] if r['turn']==1}
    first10={r['session']:r for r in groups.get('alpha10',{}).get('rows',[]) if r['turn']==1}
    pairs=[]
    for sid,a in first5.items() if args.alpha10 else []:
        b=first10[sid]
        require(all(a[k]==b[k] for k in ('input_hashes','focus_sha256','selected_keys','seed')),'First-turn strength control not matched')
        pairs.append(dict(session=sid,focus_sha256=a['focus_sha256'],input_hashes=a['input_hashes'],
            key_counts=a['key_counts'],different_output=a['output_hash']!=b['output_hash'],
            alpha5_summary=a['summary'],alpha10_summary=b['summary']))
    resume=read(args.resume/'resume-validation.json')
    require(resume['status']=='passed','Resume probe failed')
    report=dict(status='passed',scope='engineering acceptance; no edit quality scores',
        groups=groups,resources=resources(args.resources,groups),matched_first_turns=pairs,resume=resume,
        alpha10_pilot='complete' if args.alpha10 else 'not included; canceled at user request',
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    dataset=read(Path(read(args.alpha5/'plan.json')['dataset'])/'dataset.json')
    counts=Counter(t for item in dataset['samples'] for t in range(1,len(item['instructions'])+1))
    forecasts={}
    for name,g in groups.items():
        buckets=defaultdict(list)
        for row in g['rows']:
            # Reused first-turn responses save HTTP time in this control only.
            seconds=row['wall_seconds']+(row['selector_original_seconds']-row['vlm_seconds'] if row['selector_reused'] else 0)
            buckets[row['turn']].append(seconds)
        require(set(counts)<=set(buckets),'Missing pilot lengths for extrapolation')
        means={t:statistics.mean(values) for t,values in buckets.items()}
        forecasts[name]=dict(estimated_seconds=sum(counts[t]*means[t] for t in counts)+statistics.mean(g['metrics']['model_load_seconds']),
            mean_seconds_by_turn=means,pilot_samples_by_turn={t:len(v) for t,v in buckets.items()})
    report['full_runtime_estimate']=dict(method='weight pilot mean by actual evaluation turn position; restore cached selector HTTP cost',
        scope='rough projection from three sessions, no full inference launched; save/read overhead not modeled separately',
        turns_per_group=sum(counts.values()),turn_position_counts=dict(counts),groups=forecasts)
    # Full key lists already live in turn metadata; keep report compact.
    for g in groups.values():
        for row in g['rows']:row.pop('selected_keys')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(status='passed',turns=sum(g['turns'] for g in groups.values()),matched_first_turns=len(pairs),
        groups={name:g['metrics'] for name,g in groups.items()},resources=report['resources'],
        full_runtime_estimate=report['full_runtime_estimate']),ensure_ascii=False))


if __name__=='__main__':main()
