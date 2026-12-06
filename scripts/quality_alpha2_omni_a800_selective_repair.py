#!/usr/bin/env python3
"""Selective QA recovery for two authorized A800 Omni sessions, preserving originals."""
import argparse
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

BASE=Path('/media/datasets/lihaoran/chs/exp0_attention/Lance-infer-on-EdiVal')
RUN=BASE/'outputs/quality_scoring_alpha2_a800_20261031_v1'
RUNTIME=BASE/'runtime/quality_scoring_alpha2_20261031_v1'
VERSION='omni_a800_selective_20261101_v1'
ROOT=RUN/'repairs'/VERSION
SCOPES={'alpha2/omni/sample-153':[1,2,1], 'alpha2/omni/sample-63':[1,2,1,2,1,2,1]}
AUTHORIZATION='2026-11-01 primary-agent authorization: preserve all valid first answers; only a physically saved 16-token nonverdict may receive selective True/False choice; each unasked QA first uses its unchanged native unconstrained payload; never resend an ambiguous request.'


def read(path): return json.loads(Path(path).read_text())
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def digest(value): return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
def require(value,message):
    if not value: raise RuntimeError(message)
def write(path,value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.part'); temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n'); temporary.replace(path)


def evidence(folder):
    return {str(path.relative_to(folder)):sha(path) for path in sorted(folder.rglob('*'))
        if path.is_file() and path.relative_to(folder).parts[0]!='repairs' and path.name!='qa-repair-valid.json'}


def payload_identity(q,payload):
    return hashlib.sha256(('/v1/chat/completions\n'+q.canonical(payload)).encode()).hexdigest()


def stored_record(q,folder,payload):
    receipt=read(folder/'receipt.json')
    with gzip.open(folder/'request.json.gz','rt') as stream: actual=json.load(stream)
    identity=payload_identity(q,payload)
    require(receipt['path']=='/v1/chat/completions' and receipt['identity']==identity,'Ledger request identity changed')
    require(q.canonical(actual)==q.canonical(payload),'Saved request differs from the frozen payload')
    require((folder/'response.json').is_file(),'Unanswered/ambiguous saved request must not be resent')
    require(sha(folder/'response.json')==receipt.get('response_sha256'),'Saved response does not match completed receipt')
    response=read(folder/'response.json')
    reference=dict(response_path=str(folder/'response.json'),response_sha256=sha(folder/'response.json'),identity=identity)
    return response,reference


def answer_type(q,response,payload):
    require(len(response.get('choices',[]))==1,'Non-format response structure requires separate review')
    choice=response['choices'][0]; message=choice['message']; answer=q.text_response(response) or ''
    require(isinstance(answer,str) and not message.get('tool_calls') and not message.get('refusal'),'Non-format model response requires review')
    if answer.strip().lower() in {'true','false'}:
        return 'valid',answer
    usage=response.get('usage',{}); thinking=usage.get('completion_tokens_details',{}).get('reasoning_tokens',0)
    require(payload['temperature']==0 and payload['max_tokens']==16,'QA sampling changed')
    require(choice['finish_reason'] in {'length','stop'} and usage.get('completion_tokens')==16 and thinking==0,
        'Nonverdict is not the authorized saved 16-token zero-reasoning format failure')
    return 'saved_16_token_nonverdict',answer


def setup():
    sys.path.insert(0,str(RUNTIME/'scripts'))
    spec=importlib.util.spec_from_file_location('frozen_a800_native_scoring',RUNTIME/'scripts/quality_scoring.py')
    q=importlib.util.module_from_spec(spec); spec.loader.exec_module(q)
    config=read(RUN/'config-vlm.json')
    require(Path(config['run'])==RUN and config['qa_bank_readonly'] is True,'Wrong run or non-readonly QA bank')
    require(q.MODEL_REVISION=='236dfdf285828023ca3bcd3f37366c58a3469b13','Wrong judge revision')
    bank=RUN/'qa-bank'; bank_id=read(bank/'identity.json')
    require(bank_id['status']=='frozen' and bank_id['rounds']==73,'Wrong frozen QA bank')
    require(all(sha(bank/name)==expected for name,expected in bank_id['files'].items()),'Frozen QA bank file changed')
    tasks={}
    for task,counts in SCOPES.items():
        original=RUN/'tasks'/task; session=read(original/'manifest.json')['sessions'][0]
        require(session['session_id']==task.split('/',1)[1] and session['turn_count']==len(counts),'Wrong session scope')
        require(all(sha(path)==expected for path,expected in zip(session['images'],session['sha256'])),'Input image identity changed')
        components=[]
        for turn,count in enumerate(counts,1):
            key=hashlib.sha256((session['session_id']+':'+str(turn)).encode()).hexdigest(); path=bank/(key+'.json')
            require(sha(path)==bank_id['files'][path.name],'QA file identity changed')
            items=read(path)['qa_pairs']; require(len(items)==count,'QA denominator changed')
            for number,item in enumerate(items,1):
                payload=dict(model='qwen38',messages=[dict(role='user',content=[q.image_part(session['images'][turn]),dict(type='text',text=q.QA_PROMPT.format(**item))])],temperature=0,max_tokens=16)
                components.append(dict(turn=turn,qa_number=number,item=item,payload=payload,identity=payload_identity(q,payload),qa_file=str(path),qa_sha256=sha(path)))
        require(len({c['identity'] for c in components})==len(components),'Repeated identical QA payload requires occurrence review')
        previous={}; receipts=sorted((original/'requests/vlm').glob('*/receipt.json'))
        require(len(receipts)==3,'Expected the reviewed three original physical answers')
        by_identity={c['identity']:c for c in components}
        for receipt in receipts:
            value=read(receipt); identity=value['identity']
            require(identity in by_identity and identity not in previous,'Unexpected or duplicate original request')
            response,reference=stored_record(q,receipt.parent,by_identity[identity]['payload'])
            classification,_=answer_type(q,response,by_identity[identity]['payload'])
            previous[identity]=dict(folder=receipt.parent,reference=reference,classification=classification)
        require([c['identity'] in previous for c in components]==[True,True,True]+[False]*(len(components)-3),'Original request ordering differs from reviewed prefix')
        require([previous[c['identity']]['classification'] for c in components[:3]]==['valid','valid','saved_16_token_nonverdict'],'Reviewed original answer classifications changed')
        target=ROOT/'tasks'/task
        marker=original/'qa-repair-valid.json'
        if marker.exists(): require(read(marker)['version']==VERSION,'Existing repair marker belongs to another version')
        tasks[task]=dict(original=original,target=target,session=session,components=components,previous=previous)
    manifest=dict(schema='alpha2-a800-omni-selective-repair-v1',authorization=AUTHORIZATION,
        config=str(RUN/'config-vlm.json'),config_sha256=sha(RUN/'config-vlm.json'),runtime=str(RUNTIME),
        native_source_sha256=sha(RUNTIME/'scripts/quality_scoring.py'),wrapper_source=str(Path(__file__).resolve()),wrapper_sha256=sha(__file__),
        qa_bank_identity_sha256=sha(bank/'identity.json'),qa_bank_files_sha256=bank_id['files'],
        protocol='Native prompt/images/temperature0/max_tokens16 unchanged; choice is added only after a complete saved 16-token zero-reasoning nonverdict. Unasked QAs first use no choice.',
        tasks={task:dict(turns=value['session']['turn_count'],questions=len(value['components']),
            per_turn=SCOPES[task],original_evidence=evidence(value['original']),
            image_sha256=dict(zip(value['session']['images'],value['session']['sha256'])),
            components=[{k:v for k,v in c.items() if k!='payload'} for c in value['components']],
            original_request_identities=list(value['previous'])) for task,value in tasks.items()})
    manifest['identity']=digest(manifest); path=ROOT/'manifest.json'
    if path.exists(): require(read(path)==manifest,'Prepared repair manifest changed')
    else: write(path,manifest)
    return q,config,tasks,manifest


def verified_call(q,ledger,payload):
    identity=payload_identity(q,payload)
    previous=[p.parent for p in ledger.root.glob('*/receipt.json') if read(p)['identity']==identity]
    require(len(previous)<=1,'Multiple repair responses for one payload require review')
    if previous: stored_record(q,previous[0],payload)
    response=ledger.call('/v1/chat/completions',payload)
    records=[p.parent for p in ledger.root.glob('*/receipt.json') if read(p)['identity']==identity]
    require(len(records)==1,'Physical repair response is not uniquely recorded')
    saved,reference=stored_record(q,records[0],payload)
    require(saved==response,'Returned response differs from saved physical answer')
    return response,reference


def repair_one(q,config,task,value,manifest):
    original,target=value['original'],value['target']
    if (original/'qa-repair-valid.json').exists(): return
    native=q.Ledger(target/'requests/native_first',config['endpoint'])
    constrained=q.Ledger(target/'requests/constrained',config['endpoint'])
    decisions={turn:[] for turn in range(1,value['session']['turn_count']+1)}
    reused=[]; replacements=[]; new_first=[]
    for component in value['components']:
        payload=component['payload']; identity=component['identity']; previous=value['previous'].get(identity)
        if previous is not None:
            response,reference=stored_record(q,previous['folder'],payload); source='original'
        else:
            response,reference=verified_call(q,native,payload); source='native_first'
            new_first.append(dict(turn=component['turn'],qa_number=component['qa_number'],identity=identity,
                original_unconstrained_payload=True,response_path=reference['response_path'],response_sha256=reference['response_sha256']))
        classification,answer=answer_type(q,response,payload)
        effective_reference=reference
        if classification=='valid':
            if previous is not None: reused.append(reference)
        else:
            # Classification requires a physically completed ledger response;
            # no request without a saved answer can reach this branch.
            choice_payload=dict(payload,structured_outputs={'choice':['True','False']})
            replacement,effective_reference=verified_call(q,constrained,choice_payload)
            kind,answer=answer_type(q,replacement,payload)
            require(kind=='valid','Constrained answer has no verdict; keep it pending')
            replacements.append(dict(turn=component['turn'],qa_number=component['qa_number'],
                original_answer=reference,replacement_answer=effective_reference,source_stream=source,
                new_native_first=source=='native_first',reason='Physically saved 16-token zero-reasoning answer has no True/False verdict'))
        require(answer.strip().lower() in {'true','false'},'Missing effective verdict')
        decisions[component['turn']].append(dict(qa=component['item'],raw=answer,value=answer.strip().lower()=='true',
            original_answer=reference,effective_answer=effective_reference))
    task_manifest=manifest['tasks'][task]
    require(evidence(original)==task_manifest['original_evidence'],'Original artifacts changed during selective repair')
    require(all(sha(path)==expected for path,expected in task_manifest['image_sha256'].items()),'Input image changed')
    require(sha(RUN/'qa-bank/identity.json')==manifest['qa_bank_identity_sha256'],'Frozen QA identity changed')
    rows=[dict(turn=turn,QA=int(all(d['value'] for d in values)),decisions=values) for turn,values in decisions.items()]
    require([len(row['decisions']) for row in rows]==SCOPES[task],'Incomplete effective QA denominator')
    result=target/'results/omni/qa.json'
    write(result,dict(rows=rows,implementation='project-completion-v3-selective-constrained-after-recorded-format-failure',
        prompt=q.QA_PROMPT,authorization=AUTHORIZATION,manifest_identity=manifest['identity'],qa_bank_identity_sha256=manifest['qa_bank_identity_sha256']))
    alias=original/'repairs'/VERSION; alias.parent.mkdir(exist_ok=True)
    if alias.is_symlink(): require(alias.resolve()==target.resolve(),'Existing alias points elsewhere')
    elif alias.exists(): raise RuntimeError('Repair alias is occupied')
    else: alias.symlink_to(target.resolve(),target_is_directory=True)
    marker=dict(status='valid',task=task,version=VERSION,scores_relative=f'repairs/{VERSION}/results/omni/qa.json',scores_sha256=sha(result),
        authorization=AUTHORIZATION,originals_unchanged=True,reused_original_answers=reused,
        replaced_unparseable_answers=replacements,new_first_questions=new_first,
        qa_bank_identity_sha256=manifest['qa_bank_identity_sha256'],manifest_identity=manifest['identity'],
        entry=str(Path(__file__).resolve()),entry_sha256=sha(__file__),time=time.time())
    write(target/'repair-receipt.json',marker); write(original/'qa-repair-valid.json',marker)
    require(q.get_qa_score(original).resolve()==result.resolve(),'Native QA repair interface failed')


def validate(q,tasks,manifest):
    summaries=[]
    for task,value in tasks.items():
        original,target=value['original'],value['target']; m=manifest['tasks'][task]
        require(evidence(original)==m['original_evidence'],'Original artifacts differ')
        marker=read(original/'qa-repair-valid.json'); result=target/'results/omni/qa.json'
        require(marker['manifest_identity']==manifest['identity'] and marker['scores_sha256']==sha(result),'Marker identity differs')
        require(q.get_qa_score(original).resolve()==result.resolve(),'Native repair interface does not resolve')
        rows=read(result)['rows']; require([row['turn'] for row in rows]==list(range(1,m['turns']+1)),'Missing QA round')
        require([len(row['decisions']) for row in rows]==m['per_turn'],'Missing effective questions')
        flat=[d for row in rows for d in row['decisions']]
        require([d['qa'] for d in flat]==[c['item'] for c in value['components']],'Frozen QA changed')
        for row in rows:
            require(row['QA']==int(all(d['value'] for d in row['decisions'])),'Native all-True aggregation changed')
            for d in row['decisions']:
                require(d['raw'].strip().lower() in {'true','false'} and d['value']==(d['raw'].strip().lower()=='true'),'Unresolved effective answer')
        by_id={c['identity']:c for c in value['components']}
        required_native={c['identity'] for c in value['components'] if c['identity'] not in value['previous']}
        natives={}; constrained={}
        for stream,destination in [('native_first',natives),('constrained',constrained)]:
            for receipt in sorted((target/'requests'/stream).glob('*/receipt.json')):
                folder=receipt.parent
                with gzip.open(folder/'request.json.gz','rt') as source: payload=json.load(source)
                response,reference=stored_record(q,folder,payload)
                native_payload=dict(payload)
                if stream=='constrained': require(native_payload.pop('structured_outputs',None)=={'choice':['True','False']},'Wrong choice-only repair')
                identity=payload_identity(q,native_payload)
                require(identity in by_id and identity not in destination,'Unexpected/duplicate physical response')
                require(q.canonical(native_payload)==q.canonical(by_id[identity]['payload']),'Native prompt/image/sampling changed')
                destination[identity]=(response,reference)
        require(set(natives)==required_native,'Missing/extra unconstrained first calls')
        require({row['identity'] for row in marker['new_first_questions']}==required_native,'New-first marker differs')
        require(all(row['original_unconstrained_payload'] is True for row in marker['new_first_questions']),'First request was constrained')
        invalid={identity for identity,record in value['previous'].items() if record['classification']!='valid'}
        invalid |= {identity for identity,(response,_) in natives.items() if answer_type(q,response,by_id[identity]['payload'])[0]!='valid'}
        require(set(constrained)==invalid,'Choice was not restricted to saved invalid answers')
        require({row['original_answer']['identity'] for row in marker['replaced_unparseable_answers']}==invalid,'Replacement marker binding differs')
        for identity in invalid:
            old=value['previous'].get(identity)
            response,reference=stored_record(q,old['folder'],by_id[identity]['payload']) if old else natives[identity]
            require(answer_type(q,response,by_id[identity]['payload'])[0]=='saved_16_token_nonverdict','Choice lacks a saved eligible failure')
            require(answer_type(q,constrained[identity][0],by_id[identity]['payload'])[0]=='valid','Missing constrained verdict')
            marker_row=next(row for row in marker['replaced_unparseable_answers'] if row['original_answer']['identity']==identity)
            require(marker_row['original_answer']==reference and marker_row['replacement_answer']==constrained[identity][1],'Physical replacement references changed')
        expected_reused={identity for identity,old in value['previous'].items() if old['classification']=='valid'}
        require({row['identity'] for row in marker['reused_original_answers']}==expected_reused,'A valid original answer was not reused')
        for reference in marker['reused_original_answers']:
            require(reference==value['previous'][reference['identity']]['reference'],'Reused response reference differs')
        summaries.append(dict(task=task,status='passed',qa_rounds=m['turns'],effective_qa=m['questions'],
            original_physical_responses=len(value['previous']),reused_original_answers=len(expected_reused),
            replaced_saved_nonverdicts=len(invalid),new_unconstrained_first_questions=len(natives),
            repair_physical_responses=len(natives)+len(constrained),constrained_physical_responses=len(constrained),
            total_physical_responses=len(value['previous'])+len(natives)+len(constrained),
            scores_sha256=sha(result),marker_path=str(original/'qa-repair-valid.json'),marker_sha256=sha(original/'qa-repair-valid.json')))
    require(sha(RUN/'qa-bank/identity.json')==manifest['qa_bank_identity_sha256'],'QA identity changed')
    require(all(sha(RUN/'qa-bank'/name)==expected for name,expected in manifest['qa_bank_files_sha256'].items()),'Frozen QA content changed')
    output=dict(status='passed',scope=list(SCOPES),qa_rounds=sum(s['qa_rounds'] for s in summaries),effective_qa=sum(s['effective_qa'] for s in summaries),
        original_physical_responses=sum(s['original_physical_responses'] for s in summaries),repair_physical_responses=sum(s['repair_physical_responses'] for s in summaries),
        total_physical_responses=sum(s['total_physical_responses'] for s in summaries),reused_original_answers=sum(s['reused_original_answers'] for s in summaries),
        new_unconstrained_first_questions=sum(s['new_unconstrained_first_questions'] for s in summaries),constrained_physical_responses=sum(s['constrained_physical_responses'] for s in summaries),
        manifest_identity=manifest['identity'],original_artifacts_unchanged=True,qa_bank_unchanged=True,tasks=summaries,time=time.time())
    write(ROOT/'repair-validation.json',output); write(ROOT/'repair-summary.json',output); return output


def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('command',choices=['check','run','validate']); args=parser.parse_args()
    q,config,tasks,manifest=setup()
    if args.command=='check':
        result=dict(status='passed',phase='check_only',scope=list(SCOPES),qa_rounds=10,effective_qa=14,
            original_responses=6,valid_original_answers=4,recorded_format_failures=2,never_sent_questions=8,
            manifest_identity=manifest['identity'],new_model_requests=0,time=time.time())
        write(ROOT/'check.json',result); print(json.dumps(result)); return
    if args.command=='run':
        require(read(ROOT/'check.json')['manifest_identity']==manifest['identity'],'Run requires the exact completed check')
        failures=[]
        for task,value in tasks.items():
            try: repair_one(q,config,task,value,manifest)
            except Exception as error:
                failures.append(dict(task=task,error_type=type(error).__name__,message=str(error)))
                write(ROOT/'repair-errors.json',dict(failures=failures,time=time.time()))
        require(not failures,'Some sessions remain pending; original evidence retained: '+json.dumps(failures))
    result=validate(q,tasks,manifest)
    print(json.dumps({k:result[k] for k in ['status','qa_rounds','effective_qa','original_physical_responses','repair_physical_responses','total_physical_responses','reused_original_answers','new_unconstrained_first_questions','constrained_physical_responses','manifest_identity']}))


if __name__=='__main__': main()
