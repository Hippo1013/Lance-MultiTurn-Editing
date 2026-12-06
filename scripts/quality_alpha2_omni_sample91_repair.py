#!/usr/bin/env python3
"""Selective, authorized sample-91 QA recovery with original first-call protocol."""
import argparse
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

RUN=Path('/home/chs/outputs/quality_scoring_alpha2_a100_20261031_v1')
TASK='alpha2/omni/sample-91'
VERSION='omni_sample91_selective_20261101_v1'
AUTHORIZATION='2026-11-01 root task: preserve two valid answers; selectively constrain the saved 16-token nonverdict; use unconstrained protocol for the unasked fourth QA; never resend ambiguous requests.'


def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def digest(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
def require(ok,text):
    if not ok:raise RuntimeError(text)
def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.part');t.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n');t.replace(p)


def evidence(folder):
    paths=[folder/name for name in ['manifest.json','manifest-identity.json','error.json','metrics-completion.json','results/omni/scores.json','results/omni/completion.json']]
    paths+=list((folder/'requests/vlm').rglob('*'))
    return {str(p.relative_to(folder)):sha(p) for p in paths if p.is_file()}


def setup():
    stage=read(RUN/'stage-plan.json');runtime=Path(stage['runtime']);sys.path.insert(0,str(runtime/'scripts'))
    spec=importlib.util.spec_from_file_location('frozen_native_scoring',runtime/'scripts/quality_scoring.py')
    q=importlib.util.module_from_spec(spec);spec.loader.exec_module(q)
    config=read(RUN/'config-vlm.json');require(Path(config['run'])==RUN and config['qa_bank_readonly'],'Wrong run or unfrozen QA')
    original=RUN/'tasks'/TASK;target=RUN/'repairs'/VERSION/'tasks'/TASK
    session=read(original/'manifest.json')['sessions'][0]
    require(session['session_id']=='omni/sample-91' and session['turn_count']==2,'Wrong session scope')
    require(all(sha(p)==h for p,h in zip(session['images'],session['sha256'])),'Native scoring input image changed')
    bank_id=read(RUN/'qa-bank/identity.json');components=[]
    for turn in [1,2]:
        key=hashlib.sha256((session['session_id']+':'+str(turn)).encode()).hexdigest();file=RUN/'qa-bank'/(key+'.json')
        require(sha(file)==bank_id['files'][file.name],'Frozen QA changed')
        questions=read(file)['qa_pairs'];require(len(questions)==(1 if turn==1 else 3),'Wrong QA denominator')
        for number,item in enumerate(questions,1):
            payload=dict(model='qwen38',messages=[dict(role='user',content=[q.image_part(session['images'][turn]),dict(type='text',text=q.QA_PROMPT.format(**item))])],temperature=0,max_tokens=16)
            identity=hashlib.sha256(('/v1/chat/completions\n'+q.canonical(payload)).encode()).hexdigest()
            components.append(dict(turn=turn,qa_number=number,item=item,payload=payload,identity=identity,qa_file=str(file),qa_sha256=sha(file)))
    previous={}
    receipts=sorted((original/'requests/vlm').glob('*/receipt.json'));require(len(receipts)==3,'Expected exactly three retained original requests')
    for receipt in receipts:
        folder=receipt.parent;record=read(receipt)
        with gzip.open(folder/'request.json.gz','rt') as stream:payload=json.load(stream)
        identity=hashlib.sha256(('/v1/chat/completions\n'+q.canonical(payload)).encode()).hexdigest()
        require(record['identity']==identity and record['path']=='/v1/chat/completions','Original ledger identity changed')
        require((folder/'response.json').is_file(),'Ambiguous original request must not be resent')
        require(sha(folder/'response.json')==record['response_sha256'],'Original answer SHA differs from completed receipt')
        require(identity not in previous,'Multiple original answers require separate review')
        previous[identity]=folder
    require([c['identity'] in previous for c in components]==[True,True,True,False],'Original request-component alignment differs')
    for index,component in enumerate(components[:3]):
        response=read(previous[component['identity']]/'response.json');choice=response['choices'][0];text=q.text_response(response)
        if index<2:require(choice['finish_reason']=='stop' and text.strip().lower()=='true','Reviewed valid answer differs')
        else:require(choice['finish_reason']=='length' and response['usage']['completion_tokens']==16 and response['usage']['completion_tokens_details']['reasoning_tokens']==0 and text.strip().lower() not in ['true','false'],'Reviewed nonverdict differs')
    manifest=dict(schema='alpha2-omni-selective-repair-v1',authorization=AUTHORIZATION,task=TASK,turns=2,qa_questions=4,
        original_evidence=evidence(original),image_sha256=dict(zip(session['images'],session['sha256'])),qa_bank_identity_sha256=sha(RUN/'qa-bank/identity.json'),
        components=[{k:v for k,v in c.items() if k!='payload'} for c in components],original_request_identities=list(previous),
        wrapper_source=str(Path(__file__).resolve()),wrapper_sha256=sha(__file__),native_scoring_source=str(runtime/'scripts/quality_scoring.py'),native_scoring_sha256=sha(runtime/'scripts/quality_scoring.py'),
        protocol='Only the previously recorded format failure receives choice; an unasked question first uses the original unconstrained payload.')
    manifest['identity']=digest(manifest);manifest_path=RUN/'repairs'/VERSION/'manifest.json'
    if manifest_path.exists():require(read(manifest_path)==manifest,'Repair manifest changed')
    else:write(manifest_path,manifest)
    return q,config,original,target,components,previous,manifest


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--check-only',action='store_true');args=parser.parse_args()
    q,config,original,target,components,previous,manifest=setup()
    root=RUN/'repairs'/VERSION
    if args.check_only:
        value=dict(status='passed',phase='check_only',task=TASK,turns=2,questions=4,original_responses=3,valid_original_answers=2,recorded_format_failures=1,never_sent_questions=1,manifest_identity=manifest['identity'],new_model_requests=0,time=time.time())
        write(root/'check.json',value);print(json.dumps(value));return
    native=q.Ledger(target/'requests/native_first',config['endpoint']);constrained=q.Ledger(target/'requests/constrained',config['endpoint'])
    decisions={1:[],2:[]};reused=[];replacements=[];new_first=[]
    try:
        for component in components:
            payload=component['payload'];identity=component['identity'];source=previous.get(identity);reference=None
            if source is not None:
                response=read(source/'response.json');answer=q.text_response(response)
                reference=dict(response_path=str(source/'response.json'),response_sha256=sha(source/'response.json'),identity=identity)
                if answer.strip().lower() in ['true','false']:reused.append(reference)
                else:
                    replacements.append(dict(turn=component['turn'],qa_number=component['qa_number'],original_answer=reference,reason='Recorded 16-token answer has no final verdict'))
                    answer=q.text_response(constrained.call('/v1/chat/completions',dict(payload,structured_outputs={'choice':['True','False']})))
            else:
                # The first request for the never-asked QA is exactly the native payload.
                response=native.call('/v1/chat/completions',payload);answer=q.text_response(response)
                new_first.append(dict(turn=component['turn'],qa_number=component['qa_number'],identity=identity,original_unconstrained_payload=True))
                if answer.strip().lower() not in ['true','false']:
                    # Ledger.call returned a saved response; an ambiguous request raises before this branch.
                    require(len(response.get('choices',[]))==1 and response['choices'][0]['finish_reason'] in ['stop','length'] and response.get('usage',{}).get('completion_tokens_details',{}).get('reasoning_tokens',0)==0,'New native answer is not the authorized recorded format-failure type')
                    replacements.append(dict(turn=component['turn'],qa_number=component['qa_number'],reason='Saved native first answer has no final verdict',native_first_response_retained=True))
                    answer=q.text_response(constrained.call('/v1/chat/completions',dict(payload,structured_outputs={'choice':['True','False']})))
            require(answer.strip().lower() in ['true','false'],'Constrained response still has no verdict; retain it for review')
            decisions[component['turn']].append(dict(qa=component['item'],raw=answer,value=answer.strip().lower()=='true',original_answer=reference))
        require(evidence(original)==manifest['original_evidence'],'Original evidence changed during repair')
        require(all(sha(p)==h for p,h in manifest['image_sha256'].items()) and sha(RUN/'qa-bank/identity.json')==manifest['qa_bank_identity_sha256'],'Input or frozen QA identity changed during repair')
        rows=[dict(turn=turn,QA=int(all(d['value'] for d in decisions[turn])),decisions=decisions[turn]) for turn in [1,2]]
        require([len(r['decisions']) for r in rows]==[1,3],'Incomplete QA denominator')
        result=target/'results/omni/qa.json';write(result,dict(rows=rows,implementation='project-completion-v3-selective-constrained-after-recorded-format-failure',prompt=q.QA_PROMPT,authorization=AUTHORIZATION,manifest_identity=manifest['identity'],qa_bank_identity_sha256=manifest['qa_bank_identity_sha256']))
        alias=original/'repairs'/VERSION;alias.parent.mkdir(exist_ok=True)
        if alias.is_symlink():require(alias.resolve()==target.resolve(),'Repair alias points elsewhere')
        elif alias.exists():raise RuntimeError('Repair alias is occupied')
        else:alias.symlink_to(target.resolve(),target_is_directory=True)
        marker=dict(status='valid',task=TASK,version=VERSION,scores_relative=f'repairs/{VERSION}/results/omni/qa.json',scores_sha256=sha(result),authorization=AUTHORIZATION,
            originals_unchanged=True,reused_original_answers=reused,replaced_unparseable_answers=replacements,new_first_questions=new_first,
            qa_bank_identity_sha256=manifest['qa_bank_identity_sha256'],manifest_identity=manifest['identity'],entry=str(Path(__file__).resolve()),entry_sha256=sha(__file__),time=time.time())
        write(target/'repair-receipt.json',marker);write(original/'qa-repair-valid.json',marker)
        require(q.get_qa_score(original)==result or q.get_qa_score(original).resolve()==result.resolve(),'Native valid-repair interface does not resolve')
        summary=dict(status='passed',task=TASK,turns=2,effective_qa=4,reused_original_answers=len(reused),replaced_unparseable_answers=len(replacements),new_unconstrained_first_questions=len(new_first),manifest_identity=manifest['identity'],original_responses=3,repair_responses=len(list((target/'requests').glob('*/*/response.json'))),time=time.time())
        write(root/'repair-summary.json',summary);print(json.dumps(summary))
    except Exception as error:
        write(root/'repair-error.json',dict(error_type=type(error).__name__,message=str(error),time=time.time()));raise


if __name__=='__main__':main()
